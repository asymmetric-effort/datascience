// Package persist provides model serialization and deserialization utilities.
package persist

import (
	"encoding/json"
	"fmt"
	"os"
)

// ModelEnvelope wraps a serialized model with type metadata.
type ModelEnvelope struct {
	Type    string          `json:"type"`
	Version string          `json:"version"`
	Data    json.RawMessage `json:"data"`
}

// Serializable is any model that supports JSON serialization.
type Serializable interface {
	MarshalJSON() ([]byte, error)
	UnmarshalJSON([]byte) error
}

// typeRegistry maps type names to factory functions.
var typeRegistry = make(map[string]func() Serializable)

// Register adds a model type to the registry.
func Register(name string, factory func() Serializable) {
	typeRegistry[name] = factory
}

// SaveModel serializes a model to a JSON file.
func SaveModel(est Serializable, typeName, filename string) error {
	data, err := est.MarshalJSON()
	if err != nil {
		return fmt.Errorf("persist: marshal failed: %w", err)
	}
	envelope := ModelEnvelope{
		Type:    typeName,
		Version: "1.0",
		Data:    data,
	}
	// MarshalIndent can't fail: envelope contains only string + json.RawMessage
	out, _ := json.MarshalIndent(envelope, "", "  ")
	return os.WriteFile(filename, out, 0644)
}

// LoadModel deserializes a model from a JSON file using the type registry.
func LoadModel(filename string) (Serializable, string, error) {
	data, err := os.ReadFile(filename)
	if err != nil {
		return nil, "", fmt.Errorf("persist: read failed: %w", err)
	}
	var envelope ModelEnvelope
	if err := json.Unmarshal(data, &envelope); err != nil {
		return nil, "", fmt.Errorf("persist: unmarshal envelope failed: %w", err)
	}
	factory, ok := typeRegistry[envelope.Type]
	if !ok {
		return nil, "", fmt.Errorf("persist: unknown model type %q", envelope.Type)
	}
	model := factory()
	if err := model.UnmarshalJSON(envelope.Data); err != nil {
		return nil, "", fmt.Errorf("persist: unmarshal model failed: %w", err)
	}
	return model, envelope.Type, nil
}

// MarshalModel serializes a model to JSON bytes with type metadata.
func MarshalModel(est Serializable, typeName string) ([]byte, error) {
	data, err := est.MarshalJSON()
	if err != nil {
		return nil, err
	}
	envelope := ModelEnvelope{
		Type:    typeName,
		Version: "1.0",
		Data:    data,
	}
	return json.Marshal(envelope)
}

// UnmarshalModel deserializes a model from JSON bytes using the type registry.
func UnmarshalModel(data []byte) (Serializable, string, error) {
	var envelope ModelEnvelope
	if err := json.Unmarshal(data, &envelope); err != nil {
		return nil, "", err
	}
	factory, ok := typeRegistry[envelope.Type]
	if !ok {
		return nil, "", fmt.Errorf("persist: unknown model type %q", envelope.Type)
	}
	model := factory()
	if err := model.UnmarshalJSON(envelope.Data); err != nil {
		return nil, "", err
	}
	return model, envelope.Type, nil
}
