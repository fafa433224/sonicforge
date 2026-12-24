# Minimal SonicForge HTTP client. Run `sonicforge serve --port 8080` first.
require "net/http"
require "json"
require "uri"

uri = URI("http://127.0.0.1:8080/v1/sfx?meta=1")
request = Net::HTTP::Post.new(uri, "Content-Type" => "application/json")
request.body = { name: "impact", duration: 1.0, seed: 42 }.to_json
response = Net::HTTP.start(uri.host, uri.port) { |http| http.request(request) }
puts response.code
puts JSON.pretty_generate(JSON.parse(response.body))
