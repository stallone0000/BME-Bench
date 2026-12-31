package main

import (
	"bench/cornea"
	"bench/sim"
	"encoding/json"
	"os"
)

func main() {
	var b sim.Batch
	if err := json.NewDecoder(os.Stdin).Decode(&b); err != nil {
		panic(err)
	}
	m, err := cornea.Build(b.Config)
	if err != nil {
		panic(err)
	}
	ans := sim.Identify(m, b)
	if err = json.NewEncoder(os.Stdout).Encode(ans); err != nil {
		panic(err)
	}
}
