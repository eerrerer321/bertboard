using System;
using System.Diagnostics;
using System.IO;
using System.Net;

namespace Jevboard
{
    // Runs the BERT scorer (server\bert_server.py) on this computer, listening on the loopback address only.
    static class LocalServer
    {
        public const string BaseUrl = "http://127.0.0.1:8012";
        static Process process;

        // server\ and local\ sit next to bin\ in the repository.
        static readonly string root = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, ".."));

        public static void Start()
        {
            if (Healthy()) { Log.Write("bert server already running"); return; }
            string script = Path.Combine(root, @"server\bert_server.py"), model = Path.Combine(root, @"local\models\bert-base-int8");
            if (!File.Exists(script) || !File.Exists(Path.Combine(model, "model_int8.onnx"))) { Log.Write("bert server files missing"); return; }
            try
            {
                process = Process.Start(new ProcessStartInfo("python", "\"" + script + "\" \"" + model + "\" 8012 --with-parent") { UseShellExecute = false, CreateNoWindow = true, RedirectStandardInput = true });
                Log.Write("bert server starting");
            }
            catch (Exception ex) { Log.Write("bert server failed to start: " + ex.GetType().Name); }
        }

        // Only stops a server this process started.
        public static void Stop()
        {
            try { if (process != null && !process.HasExited) process.Kill(); } catch { }
        }

        public static bool Healthy()
        {
            try
            {
                HttpWebRequest request = (HttpWebRequest)WebRequest.Create(BaseUrl + "/health");
                request.Proxy = null; request.Timeout = 1000;
                using (HttpWebResponse response = (HttpWebResponse)request.GetResponse()) return response.StatusCode == HttpStatusCode.OK;
            }
            catch { return false; }
        }
    }
}
