"""Offline homophone scorer for Jevboard: a masked language model behind the /v1/systemone request shape.

For every option the span that differs from the current sentence is masked, and the model's log-probability of the
option's characters is compared with that of the current characters. Listens on the loopback address only and never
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
UNKNOWN = -30.0   # log-probability of a character the model does not know

with open(os.path.join(MODEL_DIR, "vocab.txt"), encoding="utf-8") as f:
    vocab = {line.rstrip("\n"): i for i, line in enumerate(f)}
options = ort.SessionOptions()
options.intra_op_num_threads = 2   # more threads, or spinning ones, slow the IME down and are no faster here
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
session = ort.InferenceSession(os.path.join(MODEL_DIR, "model_int8.onnx"), options, providers=["CPUExecutionProvider"])


def token(ch):
    return vocab.get(ch.lower(), vocab["[UNK]"])



def load_homophones(path):
    """character -> token ids of the characters sharing one of its readings, tone included (McBopomofo's table)."""
    by_reading, readings = {}, {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                part = line.split()
                if len(part) == 5 and part[4] == "big5" and part[0] in vocab:
                    by_reading.setdefault(part[1], []).append(vocab[part[0]])
                    readings.setdefault(part[0], []).append(part[1])
    return {ch: np.array(sorted({i for x in rs for i in by_reading[x]})) for ch, rs in readings.items()}


homophones = load_homophones(os.path.join(MODEL_DIR, "..", "..", "bpmf", "BPMFBase.txt"))
id_to_char = {i: c for c, i in vocab.items()}


def run_masked(context, current, spans):
    """Log-probabilities of every token at the masked characters, one row per (start, end) span."""
    line = [vocab["[CLS]"]] + [token(c) for c in context + current] + [vocab["[SEP]"]]
    shift = 1 + len(context)
    ids = np.tile(np.array(line, dtype=np.int64), (len(spans), 1))
    for r, (start, end) in enumerate(spans):
        ids[r, shift + start:shift + end] = vocab["[MASK]"]
    logits = session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)})[0]
    result = []
    for r, (start, end) in enumerate(spans):
        part = logits[r, shift + start:shift + end]
        result.append(part - np.logaddexp.reduce(part, axis=-1, keepdims=True))
    return result


def suspects(context, current):
    if not homophones:
        raise ValueError("no reading table")
    found = set()
    for _ in range(3):   # fixing one place can reveal the next
        spans = [(i, i + n) for n in (1, 2) for i in range(len(current) - n + 1)
                 if all(c in homophones for c in current[i:i + n])]
        if not spans:
            break
        best = (SUSPECT_GAIN, None, None)
        for (start, end), logp in zip(spans, run_masked(context, current, spans)):
            gain, text = 0.0, ""
            for row, ch in zip(logp, current[start:end]):
                ids = homophones[ch]
                top = ids[int(row[ids].argmax())]
                gain += float(row[top] - row[vocab[ch]])
                text += id_to_char[int(top)]
            if gain > SUSPECT_GAIN:
                found.update(start + i for i, (a, b) in enumerate(zip(text, current[start:end])) if a != b)
            if gain > best[0]:
                best = (gain, start, text)
        if best[1] is None:
            break
        current = current[:best[1]] + best[2] + current[best[1] + len(best[2]):]
    return sorted(found), current


def answer(state, questions):
    match = CONTEXT.match(state)
    context = match.group(1) if match else ""
    shift = 1 + len(context)   # [CLS] + context
    plans, rows = {}, {}       # rows: (current sentence, start, end) -> batch row, shared between questions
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
            rows.setdefault(key, len(rows))
            plan[oid] = key
        plans[qid] = plan
    logp = {}
    if rows:
        width = max(len(key[0]) for key in rows) + shift + 1
        ids = np.full((len(rows), width), vocab["[PAD]"], dtype=np.int64)
        mask = np.zeros_like(ids)
        for (current, start, end), r in rows.items():
            line = [vocab["[CLS]"]] + [token(c) for c in context + current] + [vocab["[SEP]"]]
            ids[r, :len(line)] = line
            mask[r, :len(line)] = 1
            ids[r, shift + start:shift + end] = vocab["[MASK]"]
        logits = session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
        for (current, start, end), r in rows.items():
            part = logits[r, shift + start:shift + end]
            logp[current, start, end] = part - np.logaddexp.reduce(part, axis=-1, keepdims=True)
    answers = {}
    for qid, plan in plans.items():
        criteria = questions[qid]["criteria"]

        def total(key, sentence):
            return sum(float(logp[key][i, vocab[c.lower()]]) if c.lower() in vocab else UNKNOWN
                       for i, c in enumerate(sentence[key[1]:key[2]]))

        oids = list(plan)
        gain = np.array([0.0 if plan[o] is None else total(plan[o], criteria[o]) - total(plan[o], plan[o][0]) for o in oids])
        p = np.exp(gain - np.logaddexp.reduce(gain))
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


if "--with-parent" in sys.argv:
    threading.Thread(target=exit_with_parent, daemon=True).start()
ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
