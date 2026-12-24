// Minimal SonicForge HTTP client (.NET 7+).
// Start the server: sonicforge serve --port 8080
using System.Net.Http;
using System.Text;

var client = new HttpClient();
var json = "{\"name\":\"impact\",\"duration\":1.0,\"seed\":42}";
var content = new StringContent(json, Encoding.UTF8, "application/json");
var response = await client.PostAsync("http://127.0.0.1:8080/v1/sfx?meta=1", content);
Console.WriteLine((int)response.StatusCode);
Console.WriteLine(await response.Content.ReadAsStringAsync());
