package persist

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"
)

// mockModel implements Serializable for testing.
type mockModel struct {
	Value float64 `json:"value"`
}

func (m *mockModel) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Value float64 `json:"value"`
	}{m.Value})
}

func (m *mockModel) UnmarshalJSON(data []byte) error {
	var aux struct {
		Value float64 `json:"value"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	m.Value = aux.Value
	return nil
}

func init() {
	Register("mock", func() Serializable { return &mockModel{} })
}

func TestSaveLoadModel(t *testing.T) {
	m := &mockModel{Value: 42.0}
	filename := "/tmp/test_model.json"
	defer os.Remove(filename)

	if err := SaveModel(m, "mock", filename); err != nil {
		t.Fatal(err)
	}

	loaded, typeName, err := LoadModel(filename)
	if err != nil {
		t.Fatal(err)
	}
	if typeName != "mock" {
		t.Errorf("expected type 'mock', got %q", typeName)
	}
	lm := loaded.(*mockModel)
	if lm.Value != 42.0 {
		t.Errorf("expected value 42.0, got %f", lm.Value)
	}
}

func TestMarshalUnmarshalModel(t *testing.T) {
	m := &mockModel{Value: 99.0}
	data, err := MarshalModel(m, "mock")
	if err != nil {
		t.Fatal(err)
	}
	loaded, typeName, err := UnmarshalModel(data)
	if err != nil {
		t.Fatal(err)
	}
	if typeName != "mock" {
		t.Error("type mismatch")
	}
	if loaded.(*mockModel).Value != 99.0 {
		t.Error("value mismatch")
	}
}

func TestLoadModelFileNotFound(t *testing.T) {
	_, _, err := LoadModel("/tmp/nonexistent_model.json")
	if err == nil {
		t.Error("file not found should error")
	}
}

func TestLoadModelInvalidJSON(t *testing.T) {
	filename := "/tmp/test_invalid_model.json"
	os.WriteFile(filename, []byte(`{bad`), 0644)
	defer os.Remove(filename)
	_, _, err := LoadModel(filename)
	if err == nil {
		t.Error("invalid JSON should error")
	}
}

func TestLoadModelUnknownType(t *testing.T) {
	filename := "/tmp/test_unknown_model.json"
	data, _ := json.Marshal(ModelEnvelope{Type: "unknown", Version: "1.0", Data: json.RawMessage(`{}`)})
	os.WriteFile(filename, data, 0644)
	defer os.Remove(filename)
	_, _, err := LoadModel(filename)
	if err == nil {
		t.Error("unknown type should error")
	}
}

func TestUnmarshalModelInvalidJSON(t *testing.T) {
	_, _, err := UnmarshalModel([]byte(`{bad`))
	if err == nil {
		t.Error("invalid JSON should error")
	}
}

func TestUnmarshalModelUnknownType(t *testing.T) {
	data, _ := json.Marshal(ModelEnvelope{Type: "unknown", Version: "1.0", Data: json.RawMessage(`{}`)})
	_, _, err := UnmarshalModel(data)
	if err == nil {
		t.Error("unknown type should error")
	}
}

func TestUnmarshalModelBadData(t *testing.T) {
	data, _ := json.Marshal(ModelEnvelope{Type: "mock", Version: "1.0", Data: json.RawMessage(`{bad`)})
	_, _, err := UnmarshalModel(data)
	if err == nil {
		t.Error("bad model data should error")
	}
}

func TestSaveModelMarshalError(t *testing.T) {
	// Create a directory where the file should go to trigger write error
	// Actually just test with a bad directory path
	m := &mockModel{Value: 1.0}
	err := SaveModel(m, "mock", "/nonexistent_dir/model.json")
	if err == nil {
		t.Error("bad path should error")
	}
}

func TestRegister(t *testing.T) {
	Register("test_type", func() Serializable { return &mockModel{} })
	_, ok := typeRegistry["test_type"]
	if !ok {
		t.Error("register should add to registry")
	}
}

func TestModelEnvelopeFields(t *testing.T) {
	m := &mockModel{Value: 1.0}
	data, _ := MarshalModel(m, "mock")
	var env ModelEnvelope
	json.Unmarshal(data, &env)
	if env.Type != "mock" {
		t.Error("type missing")
	}
	if env.Version != "1.0" {
		t.Error("version missing")
	}
}

type failMarshalModel struct{}

func (f *failMarshalModel) MarshalJSON() ([]byte, error) {
	return nil, fmt.Errorf("marshal fail")
}
func (f *failMarshalModel) UnmarshalJSON(data []byte) error { return nil }

func TestSaveModelMarshalFail(t *testing.T) {
	m := &failMarshalModel{}
	err := SaveModel(m, "fail", "/tmp/should_not_exist.json")
	if err == nil {
		t.Error("marshal failure should propagate")
	}
}

func TestMarshalModelFail(t *testing.T) {
	m := &failMarshalModel{}
	_, err := MarshalModel(m, "fail")
	if err == nil {
		t.Error("marshal failure should propagate")
	}
}

func TestLoadModelBadModelData(t *testing.T) {
	filename := "/tmp/test_bad_data_model.json"
	// Write a valid envelope JSON manually with invalid model data
	content := `{"type":"mock","version":"1.0","data":{"value":"not_a_number"}}`
	os.WriteFile(filename, []byte(content), 0644)
	defer os.Remove(filename)
	_, _, err := LoadModel(filename)
	if err == nil {
		t.Error("bad model data should error")
	}
}

func TestUnmarshalModelBadModelData(t *testing.T) {
	content := []byte(`{"type":"mock","version":"1.0","data":{"value":"not_a_number"}}`)
	_, _, err := UnmarshalModel(content)
	if err == nil {
		t.Error("bad model data should error in UnmarshalModel")
	}
}
