// Minimal SonicForge HTTP client. Run `sonicforge serve --port 8080` first.
package main

import (
	"bytes"
	"fmt"
	"io"
	"net/http"
)

func main() {
	body := bytes.NewBufferString(`{"name":"impact","duration":1.0,"seed":42}`)
	resp, err := http.Post("http://127.0.0.1:8080/v1/sfx?meta=1", "application/json", body)
	if err != nil {
		panic(err)
	}
	defer resp.Body.Close()
	out, _ := io.ReadAll(resp.Body)
	fmt.Println(resp.Status)
	fmt.Println(string(out))
}
