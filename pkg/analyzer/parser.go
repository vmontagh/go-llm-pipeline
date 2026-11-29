package analyzer

import (
	"encoding/json"
	"errors"
	"strings"

	"github.com/kaptinlin/jsonrepair"
)

// extractAllJSON returns every top-level JSON object in raw, in order. Models
// often wrap JSON in prose or code fences, or get cut off mid-object, so it
// scans for each '{' and lets jsonrepair complete objects that do not decode.
// A repaired object can still be invalid JSON, which callers reject when they
// validate it.
func extractAllJSON(raw string) []string {
	var results []string
	for rest := raw; ; {
		start := strings.IndexByte(rest, '{')
		if start < 0 {
			return results
		}
		rest = rest[start:]
		objs, n := nextJSONObjects(rest)
		results = append(results, objs...)
		rest = rest[n:]
	}
}

// nextJSONObjects decodes, or else repairs, the JSON that s starts with. It
// returns the objects found and how many bytes of s they span, so objects
// nested inside them are not extracted again.
func nextJSONObjects(s string) (objs []string, n int) {
	dec := json.NewDecoder(strings.NewReader(s))
	var msg json.RawMessage
	if err := dec.Decode(&msg); err == nil {
		return []string{string(msg)}, int(dec.InputOffset())
	}
	repaired, err := jsonrepair.Repair(s)
	// jsonrepair rejects text after the JSON; it reports where that text
	// starts, so repair only what comes before it.
	var rerr *jsonrepair.Error
	if errors.Is(err, jsonrepair.ErrUnexpectedCharacter) && errors.As(err, &rerr) && rerr.Position > 0 {
		s = string([]rune(s)[:rerr.Position])
		repaired, err = jsonrepair.Repair(s)
	}
	if err != nil {
		return nil, 1
	}
	return objectsIn(repaired), len(s)
}

// objectsIn returns the objects in a repaired value. jsonrepair wraps values
// that follow each other, such as newline-separated objects or an object
// followed by prose, in an array, so objects inside arrays are collected too.
func objectsIn(value string) []string {
	if strings.HasPrefix(value, "{") {
		return []string{value}
	}
	var values []json.RawMessage
	if err := json.Unmarshal([]byte(value), &values); err != nil {
		return nil
	}
	var objs []string
	for _, v := range values {
		objs = append(objs, objectsIn(string(v))...)
	}
	return objs
}
