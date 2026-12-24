# Examples

Small, runnable examples for the stable interfaces. The engine itself is
Python; other languages call the CLI or the HTTP API. Start the server with
`sonicforge serve --port 8080` before running the HTTP examples.

| Language | File | Interface |
| --- | --- | --- |
| Python | `python/basic.py` | SDK |
| Python | `python/sfx_pack.py` | SDK / batch |
| Python | `python/scene.py` | SDK / scene |
| Node | `node/sonicforge.mjs` | CLI wrapper |
| Node | `node/basic.mjs` | wrapper |
| Go | `go/main.go` | HTTP |
| Rust | `rust/main.rs` | HTTP |
| Bash | `bash/render.sh` | CLI |
| Bash | `bash/batch.sh` | CLI / loop |
| Java | `java/Main.java` | HTTP |
| C# | `csharp/Program.cs` | HTTP |
| Ruby | `ruby/basic.rb` | HTTP |
| PHP | `php/basic.php` | HTTP |

The JSON recipe is the same everywhere. See `docs/API.md` and
`docs/AGENT_GUIDE.md` for the full contract.
