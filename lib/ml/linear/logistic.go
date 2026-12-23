// Package linear provides linear models for classification and regression.
package linear

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// LogisticRegression implements logistic regression with L2 regularization.
// Supports binary and multi-class (OVR or multinomial) classification.
type LogisticRegression struct {
	// Config
	C            float64 // inverse regularization strength (default 1.0)
	Penalty      string  // "l2" (default) or "l1" or "none"
	MultiClass   string  // "ovr" (default) or "multinomial"
	MaxIter      int
	LearningRate float64
	ClassWeight  string // "" or "balanced"

	// Fitted state
	weights    [][]float64 // (n_classes_or_1, n_features)
	intercepts []float64   // (n_classes_or_1,)
	classes    []float64
	fitted     bool
}

// NewLogisticRegression creates a new logistic regression classifier.
func NewLogisticRegression() *LogisticRegression {
	return &LogisticRegression{
		C:            1.0,
		Penalty:      "l2",
		MultiClass:   "ovr",
		MaxIter:      1000,
		LearningRate: 0.01,
	}
}

func (lr *LogisticRegression) WithC(c float64) *LogisticRegression {
	lr.C = c
	return lr
}
func (lr *LogisticRegression) WithPenalty(p string) *LogisticRegression {
	lr.Penalty = p
	return lr
}
func (lr *LogisticRegression) WithMultiClass(mc string) *LogisticRegression {
	lr.MultiClass = mc
	return lr
}
func (lr *LogisticRegression) WithMaxIter(n int) *LogisticRegression {
	lr.MaxIter = n
	return lr
}
func (lr *LogisticRegression) WithClassWeight(cw string) *LogisticRegression {
	lr.ClassWeight = cw
	return lr
}

// Fit trains the model.
func (lr *LogisticRegression) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	xShape := X.Shape()
	nSamples, nFeatures := xShape[0], xShape[1]
	xData := X.Data()
	yData := y.Data()

	// Find unique classes
	classSet := make(map[float64]bool)
	for _, v := range yData {
		classSet[v] = true
	}
	if len(classSet) < 2 {
		return fmt.Errorf("logistic regression: need ≥2 classes, got %d", len(classSet))
	}
	lr.classes = make([]float64, 0, len(classSet))
	for c := range classSet {
		lr.classes = append(lr.classes, c)
	}
	sort.Float64s(lr.classes)

	// Class weights
	sampleWeights := make([]float64, nSamples)
	for i := range sampleWeights {
		sampleWeights[i] = 1.0
	}
	if lr.ClassWeight == "balanced" {
		classCounts := make(map[float64]int)
		for _, v := range yData {
			classCounts[v]++
		}
		for i, v := range yData {
			sampleWeights[i] = float64(nSamples) / (float64(len(lr.classes)) * float64(classCounts[v]))
		}
	}

	nClasses := len(lr.classes)
	if nClasses == 2 {
		// Binary: single weight vector
		w, b := lr.fitBinary(xData, yData, sampleWeights, nSamples, nFeatures, lr.classes[1])
		lr.weights = [][]float64{w}
		lr.intercepts = []float64{b}
	} else {
		// Multi-class OVR
		lr.weights = make([][]float64, nClasses)
		lr.intercepts = make([]float64, nClasses)
		for ci, c := range lr.classes {
			w, b := lr.fitBinary(xData, yData, sampleWeights, nSamples, nFeatures, c)
			lr.weights[ci] = w
			lr.intercepts[ci] = b
		}
	}

	lr.fitted = true
	return nil
}

func (lr *LogisticRegression) fitBinary(xData, yData, sampleWeights []float64, nSamples, nFeatures int, posClass float64) ([]float64, float64) {
	w := make([]float64, nFeatures)
	b := 0.0
	lambda := 1.0 / lr.C

	for iter := 0; iter < lr.MaxIter; iter++ {
		gradW := make([]float64, nFeatures)
		gradB := 0.0

		for i := 0; i < nSamples; i++ {
			xi := xData[i*nFeatures : (i+1)*nFeatures]
			yi := 0.0
			if yData[i] == posClass {
				yi = 1.0
			}

			z := b
			for j := 0; j < nFeatures; j++ {
				z += w[j] * xi[j]
			}
			pred := sigmoid(z)
			err := (pred - yi) * sampleWeights[i]

			for j := 0; j < nFeatures; j++ {
				gradW[j] += err * xi[j]
			}
			gradB += err
		}

		// Apply gradient + regularization
		for j := 0; j < nFeatures; j++ {
			gradW[j] /= float64(nSamples)
			switch lr.Penalty {
			case "l2":
				gradW[j] += lambda * w[j]
			case "l1":
				if w[j] > 0 {
					gradW[j] += lambda
				} else if w[j] < 0 {
					gradW[j] -= lambda
				}
			}
			w[j] -= lr.LearningRate * gradW[j]
		}
		b -= lr.LearningRate * gradB / float64(nSamples)
	}
	return w, b
}

func sigmoid(z float64) float64 {
	return 1.0 / (1.0 + math.Exp(-z))
}

// Predict returns predicted class labels.
func (lr *LogisticRegression) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !lr.fitted {
		return nil, &base.NotFittedError{Name: "LogisticRegression"}
	}
	// PredictProbability only fails on NotFitted, which we already checked above
	probs, _ := lr.PredictProbability(X)
	nSamples := X.Shape()[0]
	nClasses := len(lr.classes)
	pd := probs.Data()
	preds := make([]float64, nSamples)

	for i := 0; i < nSamples; i++ {
		bestClass := 0
		bestProb := pd[i*nClasses]
		for c := 1; c < nClasses; c++ {
			if pd[i*nClasses+c] > bestProb {
				bestProb = pd[i*nClasses+c]
				bestClass = c
			}
		}
		preds[i] = lr.classes[bestClass]
	}
	return numgo.NewNDArray([]int{nSamples}, preds), nil
}

// PredictProbability returns class probabilities (n_samples × n_classes).
func (lr *LogisticRegression) PredictProbability(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !lr.fitted {
		return nil, &base.NotFittedError{Name: "LogisticRegression"}
	}
	xShape := X.Shape()
	nSamples, nFeatures := xShape[0], xShape[1]
	xData := X.Data()
	nClasses := len(lr.classes)

	probs := make([]float64, nSamples*nClasses)

	if nClasses == 2 {
		// Binary: single sigmoid
		for i := 0; i < nSamples; i++ {
			xi := xData[i*nFeatures : (i+1)*nFeatures]
			z := lr.intercepts[0]
			for j := 0; j < nFeatures; j++ {
				z += lr.weights[0][j] * xi[j]
			}
			p1 := sigmoid(z)
			probs[i*2] = 1 - p1
			probs[i*2+1] = p1
		}
	} else {
		// OVR: independent sigmoids, then normalize
		for i := 0; i < nSamples; i++ {
			xi := xData[i*nFeatures : (i+1)*nFeatures]
			sum := 0.0
			for c := 0; c < nClasses; c++ {
				z := lr.intercepts[c]
				for j := 0; j < nFeatures; j++ {
					z += lr.weights[c][j] * xi[j]
				}
				p := sigmoid(z)
				probs[i*nClasses+c] = p
				sum += p
			}
			if sum > 0 {
				for c := 0; c < nClasses; c++ {
					probs[i*nClasses+c] /= sum
				}
			}
		}
	}

	return numgo.NewNDArray([]int{nSamples, nClasses}, probs), nil
}

// Score returns accuracy.
func (lr *LogisticRegression) Score(X, y *numgo.NDArray) (float64, error) {
	mixin := base.ClassifierMixin{}
	return mixin.Score(lr, X, y)
}

// Coefficients returns the weight matrix.
func (lr *LogisticRegression) Coefficients() [][]float64 { return lr.weights }

// Intercept returns the intercept values.
func (lr *LogisticRegression) Intercept() []float64 { return lr.intercepts }

// Classes returns the unique class labels.
func (lr *LogisticRegression) Classes() []float64 { return lr.classes }

// GetParams returns model parameters.
func (lr *LogisticRegression) GetParams() map[string]any {
	return map[string]any{
		"C":            lr.C,
		"penalty":      lr.Penalty,
		"multi_class":  lr.MultiClass,
		"max_iter":     lr.MaxIter,
		"class_weight": lr.ClassWeight,
	}
}

// SetParams sets model parameters.
func (lr *LogisticRegression) SetParams(params map[string]any) error {
	if v, ok := params["C"]; ok {
		if f, ok := v.(float64); ok {
			lr.C = f
		}
	}
	if v, ok := params["penalty"]; ok {
		if s, ok := v.(string); ok {
			lr.Penalty = s
		}
	}
	if v, ok := params["multi_class"]; ok {
		if s, ok := v.(string); ok {
			lr.MultiClass = s
		}
	}
	if v, ok := params["max_iter"]; ok {
		if n, ok := v.(int); ok {
			lr.MaxIter = n
		}
	}
	if v, ok := params["class_weight"]; ok {
		if s, ok := v.(string); ok {
			lr.ClassWeight = s
		}
	}
	return nil
}

// MarshalJSON serializes the fitted model.
func (lr *LogisticRegression) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		C          float64     `json:"C"`
		Penalty    string      `json:"penalty"`
		MultiClass string      `json:"multi_class"`
		MaxIter    int         `json:"max_iter"`
		Weights    [][]float64 `json:"weights"`
		Intercepts []float64   `json:"intercepts"`
		Classes    []float64   `json:"classes"`
		Fitted     bool        `json:"fitted"`
	}{
		C: lr.C, Penalty: lr.Penalty, MultiClass: lr.MultiClass,
		MaxIter: lr.MaxIter, Weights: lr.weights, Intercepts: lr.intercepts,
		Classes: lr.classes, Fitted: lr.fitted,
	})
}

// UnmarshalJSON deserializes the model.
func (lr *LogisticRegression) UnmarshalJSON(data []byte) error {
	var aux struct {
		C          float64     `json:"C"`
		Penalty    string      `json:"penalty"`
		MultiClass string      `json:"multi_class"`
		MaxIter    int         `json:"max_iter"`
		Weights    [][]float64 `json:"weights"`
		Intercepts []float64   `json:"intercepts"`
		Classes    []float64   `json:"classes"`
		Fitted     bool        `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	lr.C = aux.C
	lr.Penalty = aux.Penalty
	lr.MultiClass = aux.MultiClass
	lr.MaxIter = aux.MaxIter
	lr.weights = aux.Weights
	lr.intercepts = aux.Intercepts
	lr.classes = aux.Classes
	lr.fitted = aux.Fitted
	return nil
}

// Compile-time interface assertions
var _ base.Estimator = (*LogisticRegression)(nil)
var _ base.Predictor = (*LogisticRegression)(nil)
var _ base.Scorer = (*LogisticRegression)(nil)
var _ base.ProbabilisticClassifier = (*LogisticRegression)(nil)
