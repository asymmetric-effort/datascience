// Package pipeline provides Pipeline, FeatureUnion, and ColumnTransformer
// for composing ML workflows.
package pipeline

import (
	"fmt"
	"strings"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// Step is a named component in a pipeline.
type Step struct {
	Name      string
	Estimator base.Estimator
}

// Pipeline chains transforms and an optional final estimator.
type Pipeline struct {
	steps  []Step
	fitted bool
}

// NewPipeline creates a pipeline from named steps.
// All steps except the last must implement Transformer.
// The last step can be either a Transformer or a Predictor.
func NewPipeline(steps ...Step) (*Pipeline, error) {
	if len(steps) == 0 {
		return nil, fmt.Errorf("pipeline: empty pipeline (no steps)")
	}
	// Validate: all but last must be Transformer
	for i := 0; i < len(steps)-1; i++ {
		if _, ok := steps[i].Estimator.(base.Transformer); !ok {
			return nil, fmt.Errorf("pipeline: step %q must implement Transformer", steps[i].Name)
		}
	}
	return &Pipeline{steps: steps}, nil
}

// Fit fits all steps sequentially.
func (p *Pipeline) Fit(X, y *numgo.NDArray) error {
	current := X
	for i := 0; i < len(p.steps)-1; i++ {
		t, ok := p.steps[i].Estimator.(base.Transformer)
		if !ok {
			return fmt.Errorf("pipeline: step %q not a Transformer", p.steps[i].Name)
		}
		transformed, err := t.FitTransform(current, y)
		if err != nil {
			return fmt.Errorf("pipeline: step %q FitTransform failed: %w", p.steps[i].Name, err)
		}
		current = transformed
	}
	// Fit last step
	last := p.steps[len(p.steps)-1].Estimator
	if err := last.Fit(current, y); err != nil {
		return fmt.Errorf("pipeline: step %q Fit failed: %w", p.steps[len(p.steps)-1].Name, err)
	}
	p.fitted = true
	return nil
}

// Predict transforms through all steps then predicts with the last.
func (p *Pipeline) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !p.fitted {
		return nil, base.ErrNotFitted
	}
	current := X
	for i := 0; i < len(p.steps)-1; i++ {
		t := p.steps[i].Estimator.(base.Transformer)
		transformed, err := t.Transform(current)
		if err != nil {
			return nil, fmt.Errorf("pipeline: step %q Transform failed: %w", p.steps[i].Name, err)
		}
		current = transformed
	}
	pred, ok := p.steps[len(p.steps)-1].Estimator.(base.Predictor)
	if !ok {
		return nil, fmt.Errorf("pipeline: last step %q does not implement Predictor", p.steps[len(p.steps)-1].Name)
	}
	return pred.Predict(current)
}

// Transform transforms through ALL steps (all must be Transformers).
func (p *Pipeline) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !p.fitted {
		return nil, base.ErrNotFitted
	}
	current := X
	for _, step := range p.steps {
		t, ok := step.Estimator.(base.Transformer)
		if !ok {
			return nil, fmt.Errorf("pipeline: step %q does not implement Transformer", step.Name)
		}
		transformed, err := t.Transform(current)
		if err != nil {
			return nil, err
		}
		current = transformed
	}
	return current, nil
}

// FitTransform fits and transforms through all steps.
func (p *Pipeline) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	current := X
	for _, step := range p.steps {
		t, ok := step.Estimator.(base.Transformer)
		if !ok {
			return nil, fmt.Errorf("pipeline: step %q does not implement Transformer", step.Name)
		}
		transformed, err := t.FitTransform(current, y)
		if err != nil {
			return nil, err
		}
		current = transformed
	}
	p.fitted = true
	return current, nil
}

// Score transforms then scores with the last step.
func (p *Pipeline) Score(X, y *numgo.NDArray) (float64, error) {
	if !p.fitted {
		return 0, base.ErrNotFitted
	}
	current := X
	for i := 0; i < len(p.steps)-1; i++ {
		t := p.steps[i].Estimator.(base.Transformer)
		transformed, err := t.Transform(current)
		if err != nil {
			return 0, err
		}
		current = transformed
	}
	scorer, ok := p.steps[len(p.steps)-1].Estimator.(base.Scorer)
	if !ok {
		return 0, fmt.Errorf("pipeline: last step does not implement Scorer")
	}
	return scorer.Score(current, y)
}

// GetParams returns all step parameters with step__param naming.
func (p *Pipeline) GetParams() map[string]any {
	result := make(map[string]any)
	for _, step := range p.steps {
		prefix := step.Name + "__"
		for k, v := range step.Estimator.GetParams() {
			result[prefix+k] = v
		}
	}
	return result
}

// SetParams sets step parameters using step__param naming.
func (p *Pipeline) SetParams(params map[string]any) error {
	// Group params by step
	stepParams := make(map[string]map[string]any)
	for key, val := range params {
		parts := strings.SplitN(key, "__", 2)
		if len(parts) != 2 {
			return fmt.Errorf("pipeline: invalid param key %q (expected step__param)", key)
		}
		stepName, paramName := parts[0], parts[1]
		if stepParams[stepName] == nil {
			stepParams[stepName] = make(map[string]any)
		}
		stepParams[stepName][paramName] = val
	}
	for stepName, sp := range stepParams {
		found := false
		for _, step := range p.steps {
			if step.Name == stepName {
				if err := step.Estimator.SetParams(sp); err != nil {
					return err
				}
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("pipeline: step %q not found", stepName)
		}
	}
	return nil
}

// FeatureNamesOut returns the last step's feature names (if it implements FeatureNameProvider).
func (p *Pipeline) FeatureNamesOut() []string {
	last := p.steps[len(p.steps)-1].Estimator
	if fnp, ok := last.(base.FeatureNameProvider); ok {
		return fnp.FeatureNamesOut()
	}
	return nil
}

// --- FeatureUnion ---

// FeatureUnion concatenates outputs of multiple transformers column-wise.
type FeatureUnion struct {
	transformers []Step
	fitted       bool
}

// NewFeatureUnion creates a feature union from named transformers.
func NewFeatureUnion(transformers ...Step) (*FeatureUnion, error) {
	if len(transformers) == 0 {
		return nil, fmt.Errorf("pipeline: empty FeatureUnion")
	}
	for _, t := range transformers {
		if _, ok := t.Estimator.(base.Transformer); !ok {
			return nil, fmt.Errorf("pipeline: step %q must implement Transformer", t.Name)
		}
	}
	return &FeatureUnion{transformers: transformers}, nil
}

func (fu *FeatureUnion) Fit(X, y *numgo.NDArray) error {
	for _, step := range fu.transformers {
		t := step.Estimator.(base.Transformer)
		if _, err := t.FitTransform(X, y); err != nil {
			return err
		}
	}
	fu.fitted = true
	return nil
}

func (fu *FeatureUnion) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !fu.fitted {
		return nil, base.ErrNotFitted
	}
	var outputs []*numgo.NDArray
	for _, step := range fu.transformers {
		t := step.Estimator.(base.Transformer)
		out, err := t.Transform(X)
		if err != nil {
			return nil, err
		}
		outputs = append(outputs, out)
	}
	return hconcat(outputs), nil
}

func (fu *FeatureUnion) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	if err := fu.Fit(X, y); err != nil {
		return nil, err
	}
	return fu.Transform(X)
}

func (fu *FeatureUnion) GetParams() map[string]any {
	result := make(map[string]any)
	for _, step := range fu.transformers {
		prefix := step.Name + "__"
		for k, v := range step.Estimator.GetParams() {
			result[prefix+k] = v
		}
	}
	return result
}

func (fu *FeatureUnion) SetParams(params map[string]any) error {
	return nil // simplified
}

// hconcat horizontally concatenates NDArrays (column-wise).
func hconcat(arrays []*numgo.NDArray) *numgo.NDArray {
	if len(arrays) == 0 {
		return numgo.NewNDArray([]int{0, 0}, nil)
	}
	nRows := arrays[0].Shape()[0]
	totalCols := 0
	colCounts := make([]int, len(arrays))
	for i, a := range arrays {
		s := a.Shape()
		if len(s) > 1 {
			colCounts[i] = s[1]
		} else {
			colCounts[i] = 1
		}
		totalCols += colCounts[i]
	}

	data := make([]float64, nRows*totalCols)
	for row := 0; row < nRows; row++ {
		col := 0
		for ai, a := range arrays {
			ad := a.Data()
			nc := colCounts[ai]
			for c := 0; c < nc; c++ {
				data[row*totalCols+col] = ad[row*nc+c]
				col++
			}
		}
	}
	return numgo.NewNDArray([]int{nRows, totalCols}, data)
}
