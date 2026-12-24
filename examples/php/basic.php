<?php
// Minimal SonicForge HTTP client. Run `sonicforge serve --port 8080` first.
$url = 'http://127.0.0.1:8080/v1/sfx?meta=1';
$body = json_encode(['name' => 'impact', 'duration' => 1.0, 'seed' => 42]);
$ch = curl_init($url);
curl_setopt_array($ch, [
    CURLOPT_POST => true,
    CURLOPT_POSTFIELDS => $body,
    CURLOPT_HTTPHEADER => ['Content-Type: application/json'],
    CURLOPT_RETURNTRANSFER => true,
]);
$response = curl_exec($ch);
$status = curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
curl_close($ch);
echo $status, PHP_EOL, $response, PHP_EOL;
