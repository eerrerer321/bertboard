#if REPLAY
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Text;

namespace Jevboard
{
    // The replay build excludes src/LocalServer.cs. JevClient needs a constant URL,
    // so only this process registers the scheme, once the child has bound its port.
    sealed class LocalServer : IWebRequestCreate
    {
        public const string BaseUrl = "replay://loopback";
        int port;

        public static void Connect(int port)
        {
            if (port <= 0 || port > 65535 || port == 8012)
                throw new ArgumentOutOfRangeException("port");
            if (!WebRequest.RegisterPrefix(BaseUrl + "/", new LocalServer { port = port }))
                throw new InvalidOperationException("Replay prefix already in use");
        }

        public WebRequest Create(Uri uri)
        {
            var request = WebRequest.Create("http://127.0.0.1:" + port + uri.PathAndQuery);
            request.Proxy = null;
            return request;
        }

        public static bool Healthy()
        {
            var request = WebRequest.Create(BaseUrl + "/health");
            request.Timeout = 5000;
            using (var response = (HttpWebResponse)request.GetResponse())
                return response.StatusCode == HttpStatusCode.OK;
        }

        public static void Start()
        {
            throw new NotSupportedException("Only replay.py may start a server");
        }

        public static void Stop()
        {
            throw new NotSupportedException("Only replay.py may stop a server");
        }
    }

    // Settings.Dir and Log.path must stay inside the temporary executable directory,
    // even if JevClient.Suspects logs a failed HTTP request.
    static class Environment
    {
        public enum SpecialFolder
        {
            Windows,
            LocalApplicationData,
        }

        public static string GetFolderPath(SpecialFolder folder)
        {
            return folder == SpecialFolder.LocalApplicationData
                ? AppDomain.CurrentDomain.BaseDirectory
                : System.Environment.GetFolderPath(System.Environment.SpecialFolder.Windows);
        }
    }
}

namespace Jevboard.Tests
{
    // Synthetic first pages only. No App instance, UI Automation or IME input.
    static class Replay
    {
        static ILookup<char, string> readings;
        static ILookup<string, char> characters;

        static string[][] Load(string table, string data)
        {
            var rows = File.ReadLines(table, Encoding.UTF8)
                .Select(line => line.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries))
                .Where(p => p.Length == 5 && p[4] == "big5" && p[0].Length == 1)
                .ToList();
            readings = rows.ToLookup(p => p[0][0], p => p[1]);
            characters = rows.ToLookup(p => p[1], p => p[0][0]);

            var cases = new List<string[]>();
            var seen = new HashSet<string>();
            foreach (string line in File.ReadLines(data, new UTF8Encoding(false, true)))
            {
                string[] pair = line.Split('\t');
                if (
                    pair.Length != 2
                    || pair[0].Length != pair[1].Length
                    || pair[0] == pair[1]
                    || pair[0].Length > 40
                    || !seen.Add(line)
                )
                    throw new InvalidDataException("Invalid pair at line " + (cases.Count + 1));

                for (int i = 0; i < pair[0].Length; i++)
                {
                    char a = pair[0][i],
                        b = pair[1][i];
                    if (
                        a < '一'
                        || a > '\u9fff'
                        || b < '一'
                        || b > '\u9fff'
                        || (a != b && !readings[a].Intersect(readings[b]).Any())
                    )
                        throw new InvalidDataException(
                            "Invalid homophones at line " + (cases.Count + 1)
                        );
                }
                cases.Add(pair);
            }
            if (cases.Count != 85)
                throw new InvalidDataException("Expected 85 pairs, got " + cases.Count);
            return cases.ToArray();
        }

        // HardEval mode 2: reserve space for the reference and the scorer's rewrite,
        // then fill the page in BPMFBase order, including the tone in each reading.
        static List<string> Page(char current, char expected, char better)
        {
            var page = new List<string> { current.ToString() };
            if (expected != current)
                page.Add(expected.ToString());
            if (!page.Contains(better.ToString()))
                page.Add(better.ToString());
            foreach (string reading in readings[current])
            foreach (char ch in characters[reading])
            {
                string item = ch.ToString();
                if (App.IsCommonHanzi(item) && !page.Contains(item))
                    page.Add(item);
                if (page.Count == 9)
                    return page;
            }
            return page;
        }

        sealed class Result
        {
            public string Output;
            public double Ms;
            public int Pages,
                Candidates,
                Requests;
        }

        static Result Measure(string input, string expected)
        {
            var result = new Result();
            var timer = Stopwatch.StartNew();
            string better;
            var offsets = JevClient.Suspects("", input, out better);
            if (offsets == null || better == null || better.Length != input.Length)
                throw new InvalidDataException("Suspects failed or returned an invalid rewrite");

            var snapshot = new Snapshot { Current = input, Better = better };
            int last = -1;
            foreach (int offset in offsets)
            {
                if (offset <= last || offset >= input.Length)
                    throw new InvalidDataException("Invalid suspect offset");
                last = offset;
                var page = Page(input[offset], expected[offset], better[offset]);
                snapshot.Positions.Add(new Position { Offset = offset, Items = page });
                result.Candidates += page.Count;
            }

            result.Pages = offsets.Count;
            result.Output = input;
            if (offsets.Count > 0)
            {
                var changes = App.Refine(
                    snapshot,
                    (state, questions) =>
                    {
                        string error;
                        var answers = JevClient.AskSync(null, state, questions, 8000, out error);
                        if (answers == null)
                            throw new InvalidDataException("AskSync failed: " + error);
                        foreach (var q in questions)
                        {
                            JevClient.Answer answer;
                            if (
                                !answers.TryGetValue(q.Id, out answer)
                                || !answer.Ok
                                || answer.Probabilities.Count != q.Options.Count
                            )
                                throw new InvalidDataException("Incomplete answer for " + q.Id);
                        }
                        result.Requests++;
                        return answers;
                    },
                    App.MaxRounds
                );
                if (changes == null)
                    throw new InvalidDataException("Refine failed");
                result.Output = App.ApplyChanges(input, changes.FindAll(c => c.Included));
            }
            result.Ms = timer.Elapsed.TotalMilliseconds;
            return result;
        }

        static void Report(string[][] cases, Result[] results, bool wrong)
        {
            int failures = 0;
            for (int i = 0; i < results.Length; i++)
            {
                if (results[i].Output == cases[i][1])
                    continue;
                failures++;
                Console.WriteLine(
                    "{0} #{1} {2} -> {3} (expected {4})",
                    wrong ? "MISS" : "BROKE",
                    i + 1,
                    cases[i][wrong ? 0 : 1],
                    results[i].Output,
                    cases[i][1]
                );
            }
            // Nearest-rank percentiles over complete runs, including zero-page sentences.
            var ms = results.Select(r => r.Ms).OrderBy(x => x).ToArray();
            int n = ms.Length;
            Console.WriteLine(
                "{0}={1}/{2} failures={3} ms mean={4:F1} p50={5:F1} p95={6:F1} pages={7} candidates={8} requests={9}",
                wrong ? "wrong fixed" : "right kept",
                n - failures,
                n,
                failures,
                ms.Average(),
                ms[(n - 1) / 2],
                ms[(int)Math.Ceiling(n * 0.95) - 1],
                results.Sum(r => r.Pages),
                results.Sum(r => r.Candidates),
                results.Sum(r => r.Requests)
            );
        }

        static int Main(string[] args)
        {
            Console.OutputEncoding = new UTF8Encoding(false);
            System.Threading.Thread.CurrentThread.CurrentCulture = CultureInfo.InvariantCulture;
            try
            {
                if (args.Length != 4 && !(args.Length == 2 && args[1] == "--live"))
                    throw new ArgumentException("Use tests/replay.py with its private server");
                LocalServer.Connect(int.Parse(args[0]));
                if (args.Length == 2)
                {
                    JevEval.Run();
                    return 0;
                }
                var cases = Load(args[1], args[2]);
                int n = int.Parse(args[3]);
                if (n < 1 || n > cases.Length)
                    throw new ArgumentOutOfRangeException("limit");
                if (!LocalServer.Healthy())
                    throw new IOException("Replay server is unavailable");

                var wrong = new Result[n];
                var right = new Result[n];
                // One foreground composition at a time, as in the tray app.
                for (int i = 0; i < n; i++)
                {
                    try
                    {
                        wrong[i] = Measure(cases[i][0], cases[i][1]);
                        right[i] = Measure(cases[i][1], cases[i][1]);
                    }
                    catch (Exception ex)
                    {
                        throw new IOException(
                            "Line "
                                + (i + 1)
                                + (wrong[i] == null ? " wrong: " : " right: ")
                                + ex.Message
                        );
                    }
                }
                if (wrong.Concat(right).All(r => r.Requests == 0))
                    throw new InvalidDataException("No candidate questions were scored");
                Report(cases, wrong, true);
                Report(cases, right, false);
                return 0;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("FAIL: " + ex.GetBaseException().Message);
                return 1;
            }
        }
    }
}
#endif
