// Package selection provides feature selection transformers that remove
// irrelevant or redundant features.
package selection

import (
	"encoding/json"
	"math"
	"strconv"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// VarianceThreshold removes features with variance below a threshold.
// Default threshold=0 removes only constant features (zero variance).
type VarianceThreshold struct {
	threshold float64
	variances []float64
	support   []bool // true for retained features
	nInputF   int
	nOutputF  int
	fitted    bool
}

// NewVarianceThreshold creates a new VarianceThreshold with threshold=0.
func NewVarianceThreshold() *VarianceThreshold {
	return &VarianceThreshold{threshold: 0}
}

// WithThreshold sets the variance threshold.
func (v *VarianceThreshold) WithThreshold(t float64) *VarianceThreshold {
	v.threshold = t
	return v
}

// Fit computes per-feature variance and determines which to keep.
func (v *VarianceThreshold) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("VarianceThreshold requires 2D input")
	}
	nSamples, nFeatures := shape[0], shape[1]
	v.nInputF = nFeatures
	v.variances = make([]float64, nFeatures)
	v.support = make([]bool, nFeatures)
	data := X.Data()

	for j := 0; j < nFeatures; j++ {
		mean := 0.0
		for i := 0; i < nSamples; i++ {
			mean += data[i*nFeatures+j]
		}
		mean /= float64(nSamples)

		variance := 0.0
		for i := 0; i < nSamples; i++ {
			diff := data[i*nFeatures+j] - mean
			variance += diff * diff
		}
		variance /= float64(nSamples)
		v.variances[j] = variance
		v.support[j] = variance > v.threshold
	}

	v.nOutputF = 0
	for _, s := range v.support {
		if s {
			v.nOutputF++
		}
	}

	v.fitted = true
	return nil
}

// Transform removes low-variance features.
func (v *VarianceThreshold) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !v.fitted {
		return nil, base.ErrNotFitted("VarianceThreshold")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != v.nInputF {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			strconv.Itoa(v.nInputF) + " features")
	}

	nSamples := shape[0]
	src := X.Data()
	out := make([]float64, nSamples*v.nOutputF)

	for i := 0; i < nSamples; i++ {
		col := 0
		for j := 0; j < v.nInputF; j++ {
			if v.support[j] {
				out[i*v.nOutputF+col] = src[i*v.nInputF+j]
				col++
			}
		}
	}

	return numgo.NewNDArray([]int{nSamples, v.nOutputF}, out), nil
}

// FitTransform fits and transforms in one step.
func (v *VarianceThreshold) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := v.Fit(X, y...); err != nil {
		return nil, err
	}
	return v.Transform(X)
}

// GetSupport returns a boolean mask indicating which features are retained.
func (v *VarianceThreshold) GetSupport() []bool {
	if !v.fitted {
		return nil
	}
	out := make([]bool, len(v.support))
	copy(out, v.support)
	return out
}

// Variances returns the computed per-feature variances.
func (v *VarianceThreshold) Variances() []float64 {
	if !v.fitted {
		return nil
	}
	out := make([]float64, len(v.variances))
	copy(out, v.variances)
	return out
}

// FeatureNamesOut returns names of retained features.
func (v *VarianceThreshold) FeatureNamesOut() ([]string, error) {
	if !v.fitted {
		return nil, base.ErrNotFitted("VarianceThreshold")
	}
	names := make([]string, 0, v.nOutputF)
	for j := 0; j < v.nInputF; j++ {
		if v.support[j] {
			names = append(names, "x"+strconv.Itoa(j))
		}
	}
	return names, nil
}

type varianceThresholdJSON struct {
	Threshold float64   `json:"threshold"`
	Variances []float64 `json:"variances"`
	Support   []bool    `json:"support"`
	NInputF   int       `json:"n_input_features"`
	NOutputF  int       `json:"n_output_features"`
	Fitted    bool      `json:"fitted"`
}

func (v *VarianceThreshold) MarshalJSON() ([]byte, error) {
	return json.Marshal(varianceThresholdJSON{
		Threshold: v.threshold, Variances: v.variances, Support: v.support,
		NInputF: v.nInputF, NOutputF: v.nOutputF, Fitted: v.fitted,
	})
}

func (v *VarianceThreshold) UnmarshalJSON(data []byte) error {
	var val varianceThresholdJSON
	if err := json.Unmarshal(data, &val); err != nil {
		return err
	}
	v.threshold = val.Threshold
	v.variances = val.Variances
	v.support = val.Support
	v.nInputF = val.NInputF
	v.nOutputF = val.NOutputF
	v.fitted = val.Fitted
	return nil
}

// CorrelationFilter removes one feature from each pair with correlation above
// a threshold. Keeps the first feature in each correlated pair.
type CorrelationFilter struct {
	threshold float64
	support   []bool
	nInputF   int
	nOutputF  int
	fitted    bool
}

// NewCorrelationFilter creates a new CorrelationFilter with threshold=0.9.
func NewCorrelationFilter() *CorrelationFilter {
	return &CorrelationFilter{threshold: 0.9}
}

// WithThreshold sets the correlation threshold.
func (c *CorrelationFilter) WithThreshold(t float64) *CorrelationFilter {
	c.threshold = t
	return c
}

// Fit computes pairwise correlations and determines which features to drop.
func (c *CorrelationFilter) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("CorrelationFilter requires 2D input")
	}
	nSamples, nFeatures := shape[0], shape[1]
	c.nInputF = nFeatures
	c.support = make([]bool, nFeatures)
	for i := range c.support {
		c.support[i] = true
	}
	data := X.Data()

	// Compute means
	means := make([]float64, nFeatures)
	for j := 0; j < nFeatures; j++ {
		for i := 0; i < nSamples; i++ {
			means[j] += data[i*nFeatures+j]
		}
		means[j] /= float64(nSamples)
	}

	// Compute stds
	stds := make([]float64, nFeatures)
	for j := 0; j < nFeatures; j++ {
		for i := 0; i < nSamples; i++ {
			diff := data[i*nFeatures+j] - means[j]
			stds[j] += diff * diff
		}
		stds[j] = math.Sqrt(stds[j] / float64(nSamples))
	}

	// Check pairwise correlations
	for j1 := 0; j1 < nFeatures; j1++ {
		if !c.support[j1] {
			continue
		}
		for j2 := j1 + 1; j2 < nFeatures; j2++ {
			if !c.support[j2] {
				continue
			}
			if stds[j1] == 0 || stds[j2] == 0 {
				continue
			}
			cov := 0.0
			for i := 0; i < nSamples; i++ {
				cov += (data[i*nFeatures+j1] - means[j1]) * (data[i*nFeatures+j2] - means[j2])
			}
			cov /= float64(nSamples)
			corr := cov / (stds[j1] * stds[j2])
			if math.Abs(corr) > c.threshold {
				c.support[j2] = false // drop the later feature
			}
		}
	}

	c.nOutputF = 0
	for _, s := range c.support {
		if s {
			c.nOutputF++
		}
	}

	c.fitted = true
	return nil
}

// Transform removes correlated features.
func (c *CorrelationFilter) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !c.fitted {
		return nil, base.ErrNotFitted("CorrelationFilter")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != c.nInputF {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			strconv.Itoa(c.nInputF) + " features")
	}

	nSamples := shape[0]
	src := X.Data()
	out := make([]float64, nSamples*c.nOutputF)

	for i := 0; i < nSamples; i++ {
		col := 0
		for j := 0; j < c.nInputF; j++ {
			if c.support[j] {
				out[i*c.nOutputF+col] = src[i*c.nInputF+j]
				col++
			}
		}
	}

	return numgo.NewNDArray([]int{nSamples, c.nOutputF}, out), nil
}

func (c *CorrelationFilter) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := c.Fit(X, y...); err != nil {
		return nil, err
	}
	return c.Transform(X)
}

func (c *CorrelationFilter) GetSupport() []bool {
	if !c.fitted {
		return nil
	}
	out := make([]bool, len(c.support))
	copy(out, c.support)
	return out
}

func (c *CorrelationFilter) FeatureNamesOut() ([]string, error) {
	if !c.fitted {
		return nil, base.ErrNotFitted("CorrelationFilter")
	}
	names := make([]string, 0, c.nOutputF)
	for j := 0; j < c.nInputF; j++ {
		if c.support[j] {
			names = append(names, "x"+strconv.Itoa(j))
		}
	}
	return names, nil
}

type correlationFilterJSON struct {
	Threshold float64 `json:"threshold"`
	Support   []bool  `json:"support"`
	NInputF   int     `json:"n_input_features"`
	NOutputF  int     `json:"n_output_features"`
	Fitted    bool    `json:"fitted"`
}

func (c *CorrelationFilter) MarshalJSON() ([]byte, error) {
	return json.Marshal(correlationFilterJSON{
		Threshold: c.threshold, Support: c.support,
		NInputF: c.nInputF, NOutputF: c.nOutputF, Fitted: c.fitted,
	})
}

func (c *CorrelationFilter) UnmarshalJSON(data []byte) error {
	var val correlationFilterJSON
	if err := json.Unmarshal(data, &val); err != nil {
		return err
	}
	c.threshold = val.Threshold
	c.support = val.Support
	c.nInputF = val.NInputF
	c.nOutputF = val.NOutputF
	c.fitted = val.Fitted
	return nil
}

// SelectKBest selects the top-K features by a scoring function.
type SelectKBest struct {
	k         int
	scoreFunc ScoreFunc
	scores    []float64
	support   []bool
	nInputF   int
	nOutputF  int
	fitted    bool
}

// ScoreFunc is a function that scores features given X and y.
// Returns per-feature scores (higher = more important).
type ScoreFunc func(X *numgo.NDArray, y *numgo.NDArray) ([]float64, error)

// NewSelectKBest creates a new SelectKBest with k=10 and f_classif scoring.
func NewSelectKBest() *SelectKBest {
	return &SelectKBest{k: 10, scoreFunc: FClassif}
}

// WithK sets the number of features to select.
func (s *SelectKBest) WithK(k int) *SelectKBest {
	s.k = k
	return s
}

// WithScoreFunc sets the scoring function.
func (s *SelectKBest) WithScoreFunc(f ScoreFunc) *SelectKBest {
	s.scoreFunc = f
	return s
}

// Fit computes feature scores and selects top K.
func (s *SelectKBest) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("SelectKBest requires 2D input")
	}
	if len(y) == 0 {
		return base.ErrInvalidInput("SelectKBest requires y (target) for scoring")
	}
	if s.k < 1 {
		return base.ErrInvalidInput("k must be >= 1")
	}

	nFeatures := shape[1]
	s.nInputF = nFeatures

	if s.k > nFeatures {
		s.k = nFeatures
	}

	scores, err := s.scoreFunc(X, y[0])
	if err != nil {
		return err
	}
	s.scores = scores

	// Find top-K indices by score
	type indexScore struct {
		idx   int
		score float64
	}
	ranked := make([]indexScore, nFeatures)
	for i, sc := range scores {
		ranked[i] = indexScore{i, sc}
	}
	// Sort descending by score (iterative insertion sort to avoid recursion in sort)
	for i := 1; i < len(ranked); i++ {
		key := ranked[i]
		j := i - 1
		for j >= 0 && ranked[j].score < key.score {
			ranked[j+1] = ranked[j]
			j--
		}
		ranked[j+1] = key
	}

	s.support = make([]bool, nFeatures)
	for i := 0; i < s.k; i++ {
		s.support[ranked[i].idx] = true
	}
	s.nOutputF = s.k

	s.fitted = true
	return nil
}

// Transform retains only the top-K features.
func (s *SelectKBest) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("SelectKBest")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != s.nInputF {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			strconv.Itoa(s.nInputF) + " features")
	}

	nSamples := shape[0]
	src := X.Data()
	out := make([]float64, nSamples*s.nOutputF)

	for i := 0; i < nSamples; i++ {
		col := 0
		for j := 0; j < s.nInputF; j++ {
			if s.support[j] {
				out[i*s.nOutputF+col] = src[i*s.nInputF+j]
				col++
			}
		}
	}

	return numgo.NewNDArray([]int{nSamples, s.nOutputF}, out), nil
}

func (s *SelectKBest) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := s.Fit(X, y...); err != nil {
		return nil, err
	}
	return s.Transform(X)
}

// Scores returns the per-feature scores from the last Fit.
func (s *SelectKBest) Scores() []float64 {
	if !s.fitted {
		return nil
	}
	out := make([]float64, len(s.scores))
	copy(out, s.scores)
	return out
}

func (s *SelectKBest) GetSupport() []bool {
	if !s.fitted {
		return nil
	}
	out := make([]bool, len(s.support))
	copy(out, s.support)
	return out
}

func (s *SelectKBest) FeatureNamesOut() ([]string, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("SelectKBest")
	}
	names := make([]string, 0, s.nOutputF)
	for j := 0; j < s.nInputF; j++ {
		if s.support[j] {
			names = append(names, "x"+strconv.Itoa(j))
		}
	}
	return names, nil
}

type selectKBestJSON struct {
	K        int       `json:"k"`
	Scores   []float64 `json:"scores"`
	Support  []bool    `json:"support"`
	NInputF  int       `json:"n_input_features"`
	NOutputF int       `json:"n_output_features"`
	Fitted   bool      `json:"fitted"`
}

func (s *SelectKBest) MarshalJSON() ([]byte, error) {
	return json.Marshal(selectKBestJSON{
		K: s.k, Scores: s.scores, Support: s.support,
		NInputF: s.nInputF, NOutputF: s.nOutputF, Fitted: s.fitted,
	})
}

func (s *SelectKBest) UnmarshalJSON(data []byte) error {
	var val selectKBestJSON
	if err := json.Unmarshal(data, &val); err != nil {
		return err
	}
	s.k = val.K
	s.scores = val.Scores
	s.support = val.Support
	s.nInputF = val.NInputF
	s.nOutputF = val.NOutputF
	s.fitted = val.Fitted
	return nil
}

// --- Scoring functions ---

// FClassif computes ANOVA F-value between each feature and the target.
// Higher F-value = more discriminative feature.
func FClassif(X *numgo.NDArray, y *numgo.NDArray) ([]float64, error) {
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	if err := base.ValidateArray(y); err != nil {
		return nil, err
	}
	xShape := X.Shape()
	nSamples, nFeatures := xShape[0], xShape[1]
	xData := X.Data()
	yData := y.Data()

	if len(yData) != nSamples {
		return nil, base.ErrInvalidInput("X and y have different number of samples")
	}

	// Group samples by class
	classes := make(map[int][]int)
	for i, v := range yData {
		c := int(v)
		classes[c] = append(classes[c], i)
	}
	nClasses := len(classes)
	if nClasses < 2 {
		return nil, base.ErrInvalidInput("f_classif requires at least 2 classes")
	}

	scores := make([]float64, nFeatures)
	for j := 0; j < nFeatures; j++ {
		// Grand mean
		grandMean := 0.0
		for i := 0; i < nSamples; i++ {
			grandMean += xData[i*nFeatures+j]
		}
		grandMean /= float64(nSamples)

		// Between-group and within-group sum of squares
		ssBetween := 0.0
		ssWithin := 0.0
		for _, indices := range classes {
			classMean := 0.0
			for _, i := range indices {
				classMean += xData[i*nFeatures+j]
			}
			classMean /= float64(len(indices))

			ssBetween += float64(len(indices)) * (classMean - grandMean) * (classMean - grandMean)
			for _, i := range indices {
				diff := xData[i*nFeatures+j] - classMean
				ssWithin += diff * diff
			}
		}

		// F-statistic
		dfBetween := float64(nClasses - 1)
		dfWithin := float64(nSamples - nClasses)
		if dfWithin <= 0 || ssWithin == 0 {
			scores[j] = 0
		} else {
			scores[j] = (ssBetween / dfBetween) / (ssWithin / dfWithin)
		}
	}

	return scores, nil
}

// FRegression computes univariate linear regression F-value per feature.
func FRegression(X *numgo.NDArray, y *numgo.NDArray) ([]float64, error) {
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	if err := base.ValidateArray(y); err != nil {
		return nil, err
	}
	xShape := X.Shape()
	nSamples, nFeatures := xShape[0], xShape[1]
	xData := X.Data()
	yData := y.Data()

	if len(yData) != nSamples {
		return nil, base.ErrInvalidInput("X and y have different number of samples")
	}

	// y mean
	yMean := 0.0
	for _, v := range yData {
		yMean += v
	}
	yMean /= float64(nSamples)

	scores := make([]float64, nFeatures)
	for j := 0; j < nFeatures; j++ {
		// Pearson correlation → F-statistic
		xMean := 0.0
		for i := 0; i < nSamples; i++ {
			xMean += xData[i*nFeatures+j]
		}
		xMean /= float64(nSamples)

		num, denX, denY := 0.0, 0.0, 0.0
		for i := 0; i < nSamples; i++ {
			dx := xData[i*nFeatures+j] - xMean
			dy := yData[i] - yMean
			num += dx * dy
			denX += dx * dx
			denY += dy * dy
		}

		if denX == 0 || denY == 0 {
			scores[j] = 0
			continue
		}
		r := num / math.Sqrt(denX*denY)
		r2 := r * r
		df := float64(nSamples - 2)
		if r2 >= 1.0 {
			scores[j] = math.Inf(1)
		} else {
			scores[j] = r2 / (1 - r2) * df
		}
	}

	return scores, nil
}
