// Package neighbors provides k-nearest neighbors classifiers and regressors.
package neighbors

import (
	"encoding/json"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// KNeighborsClassifier implements k-nearest neighbors for classification.
type KNeighborsClassifier struct {
	NNeighbors int
	Weights    string  // "uniform" or "distance"
	Metric     string  // "euclidean", "manhattan", "chebyshev"
	P          float64 // Minkowski p (2=euclidean, 1=manhattan)

	xTrain *numgo.NDArray
	yTrain *numgo.NDArray
	fitted bool
}

func NewKNeighborsClassifier() *KNeighborsClassifier {
	return &KNeighborsClassifier{NNeighbors: 5, Weights: "uniform", Metric: "euclidean", P: 2}
}

func (k *KNeighborsClassifier) WithNNeighbors(n int) *KNeighborsClassifier {
	k.NNeighbors = n
	return k
}
func (k *KNeighborsClassifier) WithWeights(w string) *KNeighborsClassifier { k.Weights = w; return k }
func (k *KNeighborsClassifier) WithMetric(m string) *KNeighborsClassifier  { k.Metric = m; return k }

func (k *KNeighborsClassifier) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	k.xTrain = X
	k.yTrain = y
	k.fitted = true
	return nil
}

func (k *KNeighborsClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !k.fitted {
		return nil, &base.NotFittedError{Name: "KNeighborsClassifier"}
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()
	xTrain := k.xTrain.Data()
	yTrain := k.yTrain.Data()
	nTrain := k.xTrain.Shape()[0]
	preds := make([]float64, n)

	for i := 0; i < n; i++ {
		xi := xd[i*p : (i+1)*p]
		neighbors := k.findNeighbors(xi, xTrain, nTrain, p)

		// Vote
		votes := make(map[float64]float64)
		for _, nb := range neighbors {
			label := yTrain[nb.idx]
			switch k.Weights {
			case "distance":
				if nb.dist == 0 {
					votes[label] += 1e10
				} else {
					votes[label] += 1.0 / nb.dist
				}
			default: // uniform
				votes[label] += 1
			}
		}
		bestLabel, bestWeight := 0.0, -1.0
		for label, weight := range votes {
			if weight > bestWeight {
				bestWeight = weight
				bestLabel = label
			}
		}
		preds[i] = bestLabel
	}
	return numgo.NewNDArray([]int{n}, preds), nil
}

func (k *KNeighborsClassifier) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.ClassifierMixin{}).Score(k, X, y)
}

func (k *KNeighborsClassifier) GetParams() map[string]any {
	return map[string]any{"n_neighbors": k.NNeighbors, "weights": k.Weights, "metric": k.Metric}
}

func (k *KNeighborsClassifier) SetParams(params map[string]any) error {
	if v, ok := params["n_neighbors"]; ok {
		if n, ok := v.(int); ok {
			k.NNeighbors = n
		}
	}
	if v, ok := params["weights"]; ok {
		if s, ok := v.(string); ok {
			k.Weights = s
		}
	}
	if v, ok := params["metric"]; ok {
		if s, ok := v.(string); ok {
			k.Metric = s
		}
	}
	return nil
}

func (k *KNeighborsClassifier) MarshalJSON() ([]byte, error) {
	var xShape []int
	var xData, yData []float64
	if k.xTrain != nil {
		xShape = k.xTrain.Shape()
		xData = k.xTrain.Data()
	}
	if k.yTrain != nil {
		yData = k.yTrain.Data()
	}
	return json.Marshal(struct {
		NNeighbors int       `json:"n_neighbors"`
		Weights    string    `json:"weights"`
		Metric     string    `json:"metric"`
		XShape     []int     `json:"x_shape"`
		XData      []float64 `json:"x_data"`
		YData      []float64 `json:"y_data"`
		Fitted     bool      `json:"fitted"`
	}{k.NNeighbors, k.Weights, k.Metric, xShape, xData, yData, k.fitted})
}

func (k *KNeighborsClassifier) UnmarshalJSON(data []byte) error {
	var aux struct {
		NNeighbors int       `json:"n_neighbors"`
		Weights    string    `json:"weights"`
		Metric     string    `json:"metric"`
		XShape     []int     `json:"x_shape"`
		XData      []float64 `json:"x_data"`
		YData      []float64 `json:"y_data"`
		Fitted     bool      `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	k.NNeighbors = aux.NNeighbors
	k.Weights = aux.Weights
	k.Metric = aux.Metric
	if len(aux.XShape) > 0 && len(aux.XData) > 0 {
		k.xTrain = numgo.NewNDArray(aux.XShape, aux.XData)
	}
	if len(aux.YData) > 0 {
		k.yTrain = numgo.NewNDArray([]int{len(aux.YData)}, aux.YData)
	}
	k.fitted = aux.Fitted
	return nil
}

type neighbor struct {
	idx  int
	dist float64
}

func (k *KNeighborsClassifier) findNeighbors(xi, xTrain []float64, nTrain, p int) []neighbor {
	dists := make([]neighbor, nTrain)
	for j := 0; j < nTrain; j++ {
		dists[j] = neighbor{idx: j, dist: k.distance(xi, xTrain[j*p:(j+1)*p])}
	}
	sort.Slice(dists, func(a, b int) bool { return dists[a].dist < dists[b].dist })
	kk := k.NNeighbors
	if kk > nTrain {
		kk = nTrain
	}
	return dists[:kk]
}

func (k *KNeighborsClassifier) distance(a, b []float64) float64 {
	switch k.Metric {
	case "manhattan":
		sum := 0.0
		for i := range a {
			sum += math.Abs(a[i] - b[i])
		}
		return sum
	case "chebyshev":
		maxD := 0.0
		for i := range a {
			d := math.Abs(a[i] - b[i])
			if d > maxD {
				maxD = d
			}
		}
		return maxD
	default: // euclidean
		sum := 0.0
		for i := range a {
			d := a[i] - b[i]
			sum += d * d
		}
		return math.Sqrt(sum)
	}
}

// --- KNeighborsRegressor ---

type KNeighborsRegressor struct {
	NNeighbors int
	Weights    string
	Metric     string

	xTrain *numgo.NDArray
	yTrain *numgo.NDArray
	fitted bool
}

func NewKNeighborsRegressor() *KNeighborsRegressor {
	return &KNeighborsRegressor{NNeighbors: 5, Weights: "uniform", Metric: "euclidean"}
}

func (k *KNeighborsRegressor) WithNNeighbors(n int) *KNeighborsRegressor { k.NNeighbors = n; return k }
func (k *KNeighborsRegressor) WithWeights(w string) *KNeighborsRegressor { k.Weights = w; return k }
func (k *KNeighborsRegressor) WithMetric(m string) *KNeighborsRegressor  { k.Metric = m; return k }

func (k *KNeighborsRegressor) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	k.xTrain = X
	k.yTrain = y
	k.fitted = true
	return nil
}

func (k *KNeighborsRegressor) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !k.fitted {
		return nil, &base.NotFittedError{Name: "KNeighborsRegressor"}
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()
	xTrain := k.xTrain.Data()
	yTrain := k.yTrain.Data()
	nTrain := k.xTrain.Shape()[0]
	preds := make([]float64, n)

	clf := &KNeighborsClassifier{NNeighbors: k.NNeighbors, Weights: k.Weights, Metric: k.Metric}

	for i := 0; i < n; i++ {
		xi := xd[i*p : (i+1)*p]
		neighbors := clf.findNeighbors(xi, xTrain, nTrain, p)

		switch k.Weights {
		case "distance":
			sumW, sumWY := 0.0, 0.0
			for _, nb := range neighbors {
				w := 1.0
				if nb.dist > 0 {
					w = 1.0 / nb.dist
				} else {
					w = 1e10
				}
				sumW += w
				sumWY += w * yTrain[nb.idx]
			}
			if sumW > 0 {
				preds[i] = sumWY / sumW
			}
		default: // uniform
			sum := 0.0
			for _, nb := range neighbors {
				sum += yTrain[nb.idx]
			}
			preds[i] = sum / float64(len(neighbors))
		}
	}
	return numgo.NewNDArray([]int{n}, preds), nil
}

func (k *KNeighborsRegressor) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.RegressorMixin{}).Score(k, X, y)
}

func (k *KNeighborsRegressor) GetParams() map[string]any {
	return map[string]any{"n_neighbors": k.NNeighbors, "weights": k.Weights, "metric": k.Metric}
}

func (k *KNeighborsRegressor) SetParams(params map[string]any) error {
	if v, ok := params["n_neighbors"]; ok {
		if n, ok := v.(int); ok {
			k.NNeighbors = n
		}
	}
	if v, ok := params["weights"]; ok {
		if s, ok := v.(string); ok {
			k.Weights = s
		}
	}
	return nil
}

func (k *KNeighborsRegressor) MarshalJSON() ([]byte, error) {
	var xShape []int
	var xData, yData []float64
	if k.xTrain != nil {
		xShape = k.xTrain.Shape()
		xData = k.xTrain.Data()
	}
	if k.yTrain != nil {
		yData = k.yTrain.Data()
	}
	return json.Marshal(struct {
		NNeighbors int       `json:"n_neighbors"`
		Weights    string    `json:"weights"`
		Metric     string    `json:"metric"`
		XShape     []int     `json:"x_shape"`
		XData      []float64 `json:"x_data"`
		YData      []float64 `json:"y_data"`
		Fitted     bool      `json:"fitted"`
	}{k.NNeighbors, k.Weights, k.Metric, xShape, xData, yData, k.fitted})
}

func (k *KNeighborsRegressor) UnmarshalJSON(data []byte) error {
	var aux struct {
		NNeighbors int       `json:"n_neighbors"`
		Weights    string    `json:"weights"`
		Metric     string    `json:"metric"`
		XShape     []int     `json:"x_shape"`
		XData      []float64 `json:"x_data"`
		YData      []float64 `json:"y_data"`
		Fitted     bool      `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	k.NNeighbors = aux.NNeighbors
	k.Weights = aux.Weights
	k.Metric = aux.Metric
	if len(aux.XShape) > 0 && len(aux.XData) > 0 {
		k.xTrain = numgo.NewNDArray(aux.XShape, aux.XData)
	}
	if len(aux.YData) > 0 {
		k.yTrain = numgo.NewNDArray([]int{len(aux.YData)}, aux.YData)
	}
	k.fitted = aux.Fitted
	return nil
}

var _ base.Estimator = (*KNeighborsClassifier)(nil)
var _ base.Predictor = (*KNeighborsClassifier)(nil)
var _ base.Scorer = (*KNeighborsClassifier)(nil)
var _ base.Estimator = (*KNeighborsRegressor)(nil)
var _ base.Predictor = (*KNeighborsRegressor)(nil)
var _ base.Scorer = (*KNeighborsRegressor)(nil)
