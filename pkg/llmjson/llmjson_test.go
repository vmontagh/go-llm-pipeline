package llmjson_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/vmontagh/go-llm-pipeline/pkg/llmjson"
)

const (
	// maxNesting is encoding/json's limit on nested objects and arrays.
	maxNesting = 10_000
	fence      = "```"
	// rejected starts an object that cannot be repaired.
	rejected = `{"x":bad,`
)

func TestObjects(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		in   string
		want []string
	}{
		{name: "no_object", in: "no JSON here"},
		{name: "valid_object_is_compacted", in: `{ "a": [1, 2], "b": {"c": null} }`, want: []string{`{"a":[1,2],"b":{"c":null}}`}},
		{name: "prose_around_objects", in: `First {"a":1} then {"b":2}.`, want: []string{`{"a":1}`, `{"b":2}`}},
		{name: "nested_objects_belong_to_their_parent", in: `x {"a":{"b":1}} y`, want: []string{`{"a":{"b":1}}`}},
		{name: "code_fence", in: "```json\n{\"a\":1}\n```\nThanks!", want: []string{`{"a":1}`}},
		{name: "truncated_object_in_code_fence", in: "```json\n{\"a\":1,\n```", want: []string{`{"a":1}`}},
		{name: "trailing_commas", in: `{"a":[1,2,],}`, want: []string{`{"a":[1,2]}`}},
		{name: "comma_inside_a_string_is_kept", in: `{"items":["Hello,"],}`, want: []string{`{"items":["Hello,"]}`}},
		{name: "missing_commas", in: `{"a":"x" "b":["y" 2 {}]}`, want: []string{`{"a":"x","b":["y",2,{}]}`}},
		{name: "comments", in: "{\"a\":1, // one\n/* two */ \"b\":2}", want: []string{`{"a":1,"b":2}`}},
		{name: "single_quotes", in: `{'a':'say "hi" isn\'t it'}`, want: []string{`{"a":"say \"hi\" isn't it"}`}},
		{name: "line_comment_ends_at_a_carriage_return", in: "{\"a\":1,// note\r\"b\":2}", want: []string{`{"a":1,"b":2}`}},
		{name: "python_literals", in: `{"a":True,"b":False,"c":None}`, want: []string{`{"a":true,"b":false,"c":null}`}},
		{name: "plus_sign_number", in: `{"a":+5}`, want: []string{`{"a":5}`}},
		{name: "valid_escapes_are_kept", in: `{"a":"\u00e9\n\"\\"}`, want: []string{`{"a":"\u00e9\n\"\\"}`}},
		{name: "invalid_escapes_keep_their_backslash", in: `{"p":"C:\data\u00zz"}`, want: []string{`{"p":"C:\\data\\u00zz"}`}},
		{name: "control_characters_are_escaped", in: "{\"a\":\"x\ny\tz\x01\"}", want: []string{`{"a":"x\ny\tz\u0001"}`}},
		{name: "array_closed_by_a_brace", in: `{"a":[1,2}`, want: []string{`{"a":[1,2]}`}},
		{name: "bracket_after_the_outer_object_rejects_it", in: `{"a":1] "n":{"b":2}}`},
		{name: "bracket_closing_a_nested_and_the_outer_object_rejects_it", in: `{"a":{"b":1]] "n":{"c":2}}`},
		{name: "object_closed_by_a_bracket", in: `{"a":[{"b":1]}`, want: []string{`{"a":[{"b":1}]}`}},
		{name: "truncated_string_is_closed", in: `{"a":"par`, want: []string{`{"a":"par"}`}},
		{name: "truncated_escape_is_dropped", in: `{"a":"x\u00`, want: []string{`{"a":"x"}`}},
		{name: "truncated_number_keeps_its_valid_prefix", in: `{"a":1.`, want: []string{`{"a":1}`}},
		{name: "truncated_sign_is_dropped", in: `{"a":1,"b":-`, want: []string{`{"a":1}`}},
		{name: "truncated_literal_is_dropped", in: `{"a":1,"b":tr`, want: []string{`{"a":1}`}},
		{name: "truncated_key_is_dropped", in: `{"a":1,"b`, want: []string{`{"a":1}`}},
		{name: "member_without_value_is_dropped", in: `{"a":1,"b":`, want: []string{`{"a":1}`}},
		{name: "truncated_array_element_is_dropped", in: `{"a":[1,tr`, want: []string{`{"a":[1]}`}},
		{name: "unrepairable_object_hides_the_rest", in: `{"a": hello} {"b":1}`},
		{name: "unquoted_key_is_rejected", in: `{a:1}`},
		{name: "invalid_number_is_rejected", in: `{"a":01}`},
		{name: "unterminated_comment_ends_the_input", in: `{"a":1 /* note`, want: []string{`{"a":1}`}},
		{name: "repairable_object_before_an_invalid_one", in: "{\"n\":6,}\n{\"note\":\"\\uZZZZ\"}", want: []string{`{"n":6}`, `{"note":"\\uZZZZ"}`}},
		{name: "repairable_object_before_prose_with_backslashes", in: "{\"n\":6,}\nSaved to C:\\temp\\out.json", want: []string{`{"n":6}`}},
		{name: "deepest_allowed", in: `{"a":` + strings.Repeat("[", maxNesting-1), want: []string{`{"a":` + strings.Repeat("[", maxNesting-1) + strings.Repeat("]", maxNesting-1) + "}"}},
		{name: "too_deep", in: `{"a":` + strings.Repeat("[", maxNesting)},
		{name: "rejected_object_hides_its_nested_objects", in: `{"bad":hello,"nested":{"a":1}}`},
		{name: "rejected_object_hides_the_rest_of_its_code_block", in: "```json\n{\"bad\":x}\n{\"a\":1}\n  ```\n{\"b\":2}", want: []string{`{"b":2}`}},
		{name: "rejected_object_ends_at_a_code_fence", in: "```json\n{\"bad\":hello\n```\n{\"b\":2}", want: []string{`{"b":2}`}},
		{name: "truncated_string_ends_at_its_code_fence", in: "```json\n{\"a\":\"par\n```\nThanks!", want: []string{`{"a":"par"}`}},
		{name: "code_fence_inside_a_string_is_kept", in: "```json\n{\"a\":\"x ``` y\"}\n```", want: []string{"{\"a\":\"x ``` y\"}"}},
		{name: "truncated_escape_ends_at_its_code_fence", in: "```json\n{\"a\":\"x\\u12\n```\n```json\n{\"b\":2}\n```", want: []string{`{"a":"x"}`, `{"b":2}`}},
		{name: "truncated_escape_ends_at_its_crlf_code_fence", in: "```json\r\n{\"a\":\"x\\u12\r\n```\r\n```json\r\n{\"b\":2}\r\n```", want: []string{`{"a":"x"}`, `{"b":2}`}},
		{name: "code_fence_inside_a_string_before_a_truncated_one", in: "```json\n{\"a\":\"x ``` y\",\"b\":\"par\n```\nThanks!", want: []string{"{\"a\":\"x ``` y\",\"b\":\"par\"}"}},
		{name: "truncated_string_before_a_fence_and_another_object", in: "```json\n{\"a\":\"par\n```\n{\"b\":2}", want: []string{`{"a":"par"}`, `{"b":2}`}},
		{name: "truncated_string_before_an_indented_crlf_fence", in: "```json\r\n{\"a\":\"par\r\n  ```", want: []string{`{"a":"par"}`}},
		{name: "rejected_object_with_truncated_string_in_a_fence", in: "```json\n{\"bad\":hello,\"s\":\"par\n```\n{\"b\":2}", want: []string{`{"b":2}`}},
		{name: "inline_backticks_before_a_fenced_truncated_string", in: "Use ``` blocks.\n```json\n{\"a\":\"par\n```\nThanks!", want: []string{`{"a":"par"}`}},
		{name: "inline_backticks_between_fenced_objects", in: "```json\n{\"a\":1}\nsee ``` here\n{\"b\":\"par\n```\nok", want: []string{`{"a":1}`, `{"b":"par"}`}},
		{name: "inline_backticks_inside_an_object_reject_it", in: "{\"a\":1, ``` note \"nested\":{\"b\":2}}"},
		{name: "open_block_comment_ends_at_a_closing_fence", in: "```json\n{\"a\":1, /* unfinished\n```\n{\"b\":2}", want: []string{`{"a":1}`, `{"b":2}`}},
		{name: "block_comment_does_not_cross_a_fence", in: "```json\n{\"a\":1, /* x\n```\n*/ \"b\":2}", want: []string{`{"a":1}`}},
		{name: "truncated_number_before_a_code_fence", in: "```json\n{\"a\":1.\n```", want: []string{`{"a":1}`}},
		{name: "truncated_literal_before_a_code_fence", in: "```json\n{\"a\":1,\"b\":tr\n```", want: []string{`{"a":1}`}},
		{name: "escaped_apostrophe_in_double_quotes_keeps_its_backslash", in: `{"p":"C:\'data"}`, want: []string{`{"p":"C:\\'data"}`}},
		{name: "lone_sign_is_rejected", in: `{"a":[+"x"]}`},
		{name: "number_with_trailing_junk_at_the_end", in: `{"a":12e+`, want: []string{`{"a":12}`}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			got := llmjson.Objects(tc.in)

			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("Objects(%q) mismatch (-want +got):\n%s", tc.in, diff)
			}
		})
	}
}

// FuzzObjects checks that every object returned is valid JSON that Objects
// returns unchanged, and that a valid JSON object keeps its meaning.
func FuzzObjects(f *testing.F) {
	for _, seed := range []string{
		`{"a":[1,"x",{"b":null}]}`, `{'a':True,}`, `x {"a":"\u00`, "```json\n{\"a\":1", `{"a":"C:\d"} {"b":-`,
	} {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, in string) {
		got := llmjson.Objects(in)
		for _, obj := range got {
			if !json.Valid([]byte(obj)) {
				t.Fatalf("Objects(%q) returned invalid JSON %q", in, obj)
			}
			if diff := cmp.Diff([]string{obj}, llmjson.Objects(obj)); diff != "" {
				t.Fatalf("Objects(%q) is not stable (-want +got):\n%s", obj, diff)
			}
		}
		var want map[string]any
		if !strings.Contains(in, fence) {
			if diff := cmp.Diff([]string(nil), llmjson.Objects(rejected+in)); diff != "" {
				t.Fatalf("Objects(%q) returned data after a rejected object (-want +got):\n%s", rejected+in, diff)
			}
		}
		if json.Unmarshal([]byte(in), &want) != nil || want == nil {
			return
		}
		if len(got) != 1 {
			t.Fatalf("Objects(%q) = %q, want one object", in, got)
		}
		var gotObj map[string]any
		if err := json.Unmarshal([]byte(got[0]), &gotObj); err != nil {
			t.Fatalf("json.Unmarshal(%q) = %v", got[0], err)
		}
		if diff := cmp.Diff(want, gotObj); diff != "" {
			t.Fatalf("Objects(%q) changed the object (-want +got):\n%s", in, diff)
		}
	})
}
