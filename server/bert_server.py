"""Offline homophone scorer for Jevboard: a masked language model behind the /v1/systemone request shape.

For every option the span that differs from the current sentence is masked, and the model's log-probability of the
option's characters is compared with that of the current characters. Characters of a longer span are scored left to
right, each knowing the ones before it, so that they have to form a word together. Listens on the loopback address only and never
logs sentences. Needs numpy and onnxruntime.

/suspects returns the offsets worth opening the IME's candidate list for: places where a character (or two adjacent
ones) with the same Bopomofo reading fits the sentence better than what is there.
"""
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort

MODEL_DIR, PORT = sys.argv[1], int(sys.argv[2])
CONTEXT = re.compile("^這句話前面已輸入的文字：「(.*)」\n", re.S)   # written by BuildQuestions in src/Program.cs
SUSPECT_GAIN = 0.4   # log-probability gain; deliberately below what the app needs to accept a change
SURE_GAIN = 1.5   # enough to change the sentence without asking about every candidate
SCAN_BUDGET = 1024   # token positions across all masked rows, always allow the initial scan
FAST_GAIN = 3.0   # skip another full scan for one strong edit, still verify the IME page
UNKNOWN = -30.0   # log-probability of a character the model does not know

with open(os.path.join(MODEL_DIR, "vocab.txt"), encoding="utf-8") as f:
    vocab = {line.rstrip("\n"): i for i, line in enumerate(f)}
options = ort.SessionOptions()
# Leave room for the IME and editor. Four workers won on the 12-thread
# laptop; keep the previous setting on smaller or unknown machines.
options.intra_op_num_threads = 4 if (os.cpu_count() or 1) >= 8 else 2
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
masked_model = os.path.join(MODEL_DIR, "masked_int8.onnx")
masked_only = os.path.isfile(masked_model)
model = masked_model if masked_only else os.path.join(MODEL_DIR, "model_int8.onnx")
session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def token(ch):
    return vocab.get(ch.lower(), vocab["[UNK]"])


def common(ch):
    """Same rule as IsCommonHanzi in src/Program.cs: the app never proposes anything else."""
    try:
        code = ch.encode("cp950")
    except UnicodeEncodeError:
        return False
    return len(code) == 2 and b"\xa4\x40" <= code <= b"\xc6\x7e"


def load_homophones(path):
    """character -> token ids of the characters sharing one of its readings, tone included (McBopomofo's table)."""
    by_reading, readings = {}, {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                part = line.split()
                if len(part) == 5 and part[4] == "big5" and part[0] in vocab:
                    if common(part[0]):
                        by_reading.setdefault(part[1], []).append(vocab[part[0]])
                    readings.setdefault(part[0], []).append(part[1])
    return {ch: np.array(sorted({i for x in rs for i in by_reading.get(x, [])} | {vocab[ch]})) for ch, rs in readings.items()}


homophones = load_homophones(os.path.join(MODEL_DIR, "..", "..", "bpmf", "BPMFBase.txt"))
id_to_char = {i: c for c, i in vocab.items()}


def run_masked(context, rows):
    """Log-probabilities of every token at the characters start..end of each (sentence, start, end, filled) row: the
    span is masked except for its first characters, which are replaced by `filled`."""
    shift = 1 + len(context)
    ids = np.full((len(rows), shift + max(len(row[0]) for row in rows) + 1), vocab["[PAD]"], dtype=np.int64)
    mask = np.zeros_like(ids)
    for r, (sentence, start, end, filled) in enumerate(rows):
        line = [vocab["[CLS]"]] + [token(c) for c in context + sentence] + [vocab["[SEP]"]]
        line[shift + start:shift + end] = [token(c) for c in filled] + [vocab["[MASK]"]] * (end - start - len(filled))
        ids[r, :len(line)] = line
        mask[r, :len(line)] = 1
    inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
    positions = np.array([(r, shift + i) for r, (_, a, b, _) in enumerate(rows)
                          for i in range(a, b)], dtype=np.int64)
    if masked_only:
        inputs["positions"] = positions
    logits = session.run(None, inputs)[0]
    if not masked_only:
        logits = logits[positions[:, 0], positions[:, 1]]
    # Stable log-softmax, vectorized over the selected rows only.
    logits -= logits.max(axis=1, keepdims=True)
    logits -= np.log(np.exp(logits).sum(axis=1, keepdims=True))
    return np.split(logits, np.cumsum([b - a for _, a, b, _ in rows])[:-1])


# Veto changes in this direction only. Keep an existing Taiwanese spelling
# without forcing e.g. all names containing 周 to use 週.
PROTECTED = {"你妳", "妳你", "他她", "她他", "闆板", "裡里", "週周"}


def protected(original, replacement):
    return any(a + b in PROTECTED for a, b in zip(original, replacement))


def suspects(context, current):
    if not homophones:
        raise ValueError("no reading table")
    found = set()
    sure = None   # the sentence once only doubtful changes are left
    remaining = SCAN_BUDGET
    width = len(context) + len(current) + 2
    for round_index in range(5):   # fixing one place can reveal the next
        spans = [(i, i + n) for n in (1, 2) for i in range(len(current) - n + 1)
                 if all(c in homophones for c in current[i:i + n])]
        # Rescanning a long composition scales quadratically. Keep a complete
        # first pass and let the candidate verifier handle unresolved places.
        if not spans or (round_index and len(spans) * width > remaining):
            break
        remaining -= len(spans) * width
        gains = []   # (gain, start, text)
        pairs = []   # (start, first character, its log-probability)
        for (start, end), logp in zip(spans, run_masked(context, [(current, a, b, "") for a, b in spans])):
            ids = homophones[current[start]]
            ranked = [id_to_char[int(i)] for i in ids[np.argsort(-logp[0][ids])]]
            if end - start == 1:
                gains.append((float(logp[0][vocab[ranked[0]]] - logp[0][vocab[current[start]]]), start, ranked[0]))
                continue
            second = homophones[current[start + 1]]
            if ranked[0] == current[start] and int(second[logp[1][second].argmax()]) == vocab[current[start + 1]]:
                continue
            for first in dict.fromkeys(ranked[:2] + [current[start]]):
                pairs.append((start, first, float(logp[0][vocab[first]])))
        if pairs:
            remaining -= len(pairs) * width
            scored = {}
            for (start, first, score), logp in zip(pairs, run_masked(context, [(current, a, a + 2, c) for a, c, _ in pairs])):
                ids = homophones[current[start + 1]]
                top = int(ids[logp[1][ids].argmax()])
                scored.setdefault(start, []).append((score + float(logp[1][top]), first + id_to_char[top]))
                if first == current[start]:
                    keep = score + float(logp[1][vocab[current[start + 1]]])
                    scored[start].append((keep, current[start:start + 2]))
            for start, texts in scored.items():
                keep = next(score for score, text in texts if text == current[start:start + 2])
                score, text = max(texts)
                gains.append((score - keep, start, text))
        gains = [(gain, i, text) for gain, i, text in gains
                 if gain > SUSPECT_GAIN and not protected(current[i:i + len(text)], text)]
        if not gains:
            break
        for _, start, text in gains:
            found.update(start + i for i, c in enumerate(text) if c != current[start + i])
        gains.sort(reverse=True)
        if gains[0][0] <= SURE_GAIN:
            sure = current
            break
        changed = []   # one round takes several changes as long as they are too far apart to be one mistake
        for gain, start, text in gains:
            if gain > SURE_GAIN and all(abs(start - s) > 3 for s in changed):
                current = current[:start] + text + current[start + len(text):]
                changed.append(start)
        if round_index == 0 and len(found) == 1 and gains[0][0] > FAST_GAIN:
            break
    return sorted(found), sure or current


def answer(state, questions):
    match = CONTEXT.match(state)
    context = match.group(1) if match else ""
    plans, rows = {}, {}   # rows: (current sentence, start, end, filled) -> batch row, shared between questions
    for qid, q in questions.items():
        criteria = q["criteria"]
        current = criteria[q["keep"]]
        plan = {}
        for oid, sentence in criteria.items():
            diff = [i for i, (a, b) in enumerate(zip(current, sentence)) if a != b]
            if len(sentence) != len(current):
                raise ValueError("options must have equal length")
            if not diff:
                plan[oid] = None
                continue
            key = (current, diff[0], diff[-1] + 1)
            for text in (current, sentence):
                for i in range(key[1], key[2]):
                    rows.setdefault(key + (text[key[1]:i].lower(),), len(rows))
            plan[oid] = key
        plans[qid] = plan
    logp = dict(zip(rows, run_masked(context, list(rows)))) if rows else {}
    answers = {}
    for qid, plan in plans.items():
        criteria = questions[qid]["criteria"]

        def total(key, sentence):
            text = sentence[key[1]:key[2]].lower()
            return sum(float(logp[key + (text[:i],)][i, vocab[c]]) if c in vocab else UNKNOWN for i, c in enumerate(text))

        oids = list(plan)
        gain = np.array([0.0 if plan[o] is None else total(plan[o], criteria[o]) - total(plan[o], plan[o][0]) for o in oids])
        p = np.exp(gain - np.logaddexp.reduce(gain))
        # The IME can offer a protected spelling even when a different
        # homophone triggered this page. Count its mass as keeping the input.
        keep = questions[qid]["keep"]
        for i, oid in enumerate(oids):
            if oid != keep and protected(criteria[keep], criteria[oid]):
                p[oids.index(keep)] += p[i]
                p[i] = 0
        best = int(p.argmax())
        answers[qid] = {"type": "choice", "choice": oids[best], "confidence": float(p[best]),
                        "probabilities": {o: float(min(1.0, x)) for o, x in zip(oids, p)}}
    return answers


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(200 if self.path == "/health" else 404, {})

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/suspects":
                offsets, better = suspects(body["context"], body["current"])
                self.reply(200, {"offsets": offsets, "better": better})
                return
            self.reply(200, {"answers": answer(body["state"], body["questions"])})
        except (KeyError, TypeError, ValueError) as e:
            self.reply(400, {"error": type(e).__name__})

    def log_message(self, *args):
        pass


def exit_with_parent():
    sys.stdin.buffer.read()   # Jevboard holds the other end; it closes when Jevboard exits or crashes
    os._exit(0)


if __name__ == "__main__":
    if "--with-parent" in sys.argv:
        threading.Thread(target=exit_with_parent, daemon=True).start()
    with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
        if PORT == 0:  # Isolated test runs request a free loopback port.
            print(server.server_port, flush=True)
        server.serve_forever()
