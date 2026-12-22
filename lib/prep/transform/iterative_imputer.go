package transform

import (
	"encoding/json"
	"math"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// IterativeImputer fills missing values using MICE (Multiple Imputation
// by Chained Equations). Each feature with missing values is modeled as a
// function of the other features using simple linear regression, and the
// process is repeated for max_iter rounds until convergence.
type IterativeImputer struct {
	maxIter     int
	tol         float64
	initialFill []float64 // per-feature initial fill (column means)
	nFeatures   int
	fitted      bool
}

// NewIterativeImputer creates a new IterativeImputer with max_iter=10, tol=1e-3.
func NewIterativeImputer() *IterativeImputer {
	return &IterativeImputer{maxIter: 10, tol: 1e-3}
}

// WithMaxIter sets the maximum number of imputation rounds.
func (imp *IterativeImputer) WithMaxIter(n int) *IterativeImputer {
	imp.maxIter = n
	return imp
}

// WithTol sets the convergence tolerance.
func (imp *IterativeImputer) WithTol(t float64) *IterativeImputer {
	imp.tol = t
	return imp
}

// Fit learns initial fill values (column means) from training data.
func (imp *IterativeImputer) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("IterativeImputer requires 2D input")
	}
	nSamples, nFeatures := shape[0], shape[1]
	imp.nFeatures = nFeatures
	imp.initialFill = make([]float64, nFeatures)
	data := X.Data()

	for j := 0; j < nFeatures; j++ {
		sum, count := 0.0, 0
		for i := 0; i < nSamples; i++ {
			v := data[i*nFeatures+j]
			if !math.IsNaN(v) {
				sum += v
				count++
			}
		}
		if count > 0 {
			imp.initialFill[j] = sum / float64(count)
		}
	}

	imp.fitted = true
	return nil
}

// Transform fills NaN values using iterative regression imputation.
func (imp *IterativeImputer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !imp.fitted {
		return nil, base.ErrNotFitted("IterativeImputer")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != imp.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			itoa(imp.nFeatures) + " features")
	}

	nSamples := shape[0]
	src := X.Data()
	current := make([]float64, len(src))
	copy(current, src)

	// Find which positions are missing
	missing := make([]bool, len(current))
	for i := range current {
		if math.IsNaN(current[i]) {
			missing[i] = true
			// Initial fill with column mean
			col := i % imp.nFeatures
			current[i] = imp.initialFill[col]
		}
	}

	// Iterative imputation rounds
	for iter := 0; iter < imp.maxIter; iter++ {
		prev := make([]float64, len(current))
		copy(prev, current)

		// For each feature with missing values, regress on other features
		for j := 0; j < imp.nFeatures; j++ {
			// Check if any values are missing in this column
			hasMissing := false
			for i := 0; i < nSamples; i++ {
				if missing[i*imp.nFeatures+j] {
					hasMissing = true
					break
				}
			}
			if !hasMissing {
				continue
			}

			// Collect training rows (where this column is NOT missing)
			// and predict missing values using other columns
			imp.regressAndFill(current, missing, nSamples, j)
		}

		// Check convergence
		maxDiff := 0.0
		for i := range current {
			if missing[i] {
				diff := math.Abs(current[i] - prev[i])
				if diff > maxDiff {
					maxDiff = diff
				}
			}
		}
		if maxDiff < imp.tol {
			break
		}
	}

	return numgo.NewNDArray([]int{nSamples, imp.nFeatures}, current), nil
}

// regressAndFill performs simple linear regression for a target column
// using all other columns as predictors, then fills missing values.
func (imp *IterativeImputer) regressAndFill(data []float64, missing []bool, nSamples, targetCol int) {
	nF := imp.nFeatures

	// Collect training rows (where targetCol is NOT missing)
	var trainX [][]float64 // predictor rows
	var trainY []float64   // target values

	for i := 0; i < nSamples; i++ {
		if missing[i*nF+targetCol] {
			continue
		}
		row := make([]float64, nF-1)
		k := 0
		for j := 0; j < nF; j++ {
			if j == targetCol {
				continue
			}
			row[k] = data[i*nF+j]
			k++
		}
		trainX = append(trainX, row)
		trainY = append(trainY, data[i*nF+targetCol])
	}

	if len(trainX) < 2 || nF-1 == 0 {
		// Not enough data or no predictors — keep initial fill (column mean)
		return
	}

	// Simple OLS: y = X * beta + intercept
	// Using normal equations: beta = (X'X)^-1 X'y
	nPred := nF - 1
	coefs, intercept := simpleOLS(trainX, trainY, nPred)

	// Predict and fill missing values
	for i := 0; i < nSamples; i++ {
		if !missing[i*nF+targetCol] {
			continue
		}
		pred := intercept
		k := 0
		for j := 0; j < nF; j++ {
			if j == targetCol {
				continue
			}
			pred += data[i*nF+j] * coefs[k]
			k++
		}
		data[i*nF+targetCol] = pred
	}
}

// simpleOLS computes OLS coefficients using normal equations.
// Returns (coefficients, intercept).
func simpleOLS(X [][]float64, y []float64, nPred int) ([]float64, float64) {
	n := len(X)
	if n == 0 || nPred == 0 {
		return make([]float64, nPred), 0
	}

	// Augment X with column of 1s for intercept
	nCols := nPred + 1
	// Compute X'X (nCols x nCols)
	xtx := make([]float64, nCols*nCols)
	xty := make([]float64, nCols)

	for i := 0; i < n; i++ {
		for j := 0; j < nPred; j++ {
			for k := 0; k < nPred; k++ {
				xtx[j*nCols+k] += X[i][j] * X[i][k]
			}
			xtx[j*nCols+nPred] += X[i][j] // X'*1
			xtx[nPred*nCols+j] += X[i][j] // 1'*X
			xty[j] += X[i][j] * y[i]
		}
		xtx[nPred*nCols+nPred] += 1 // 1'*1
		xty[nPred] += y[i]          // 1'*y
	}

	// Solve via Gaussian elimination (iterative, no recursion)
	beta := gaussianElimination(xtx, xty, nCols)

	coefs := beta[:nPred]
	intercept := beta[nPred]
	return coefs, intercept
}

// gaussianElimination solves Ax=b via Gaussian elimination with partial pivoting.
func gaussianElimination(A []float64, b []float64, n int) []float64 {
	// Augmented matrix [A|b]
	aug := make([]float64, n*(n+1))
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			aug[i*(n+1)+j] = A[i*n+j]
		}
		aug[i*(n+1)+n] = b[i]
	}

	// Forward elimination with partial pivoting
	for col := 0; col < n; col++ {
		// Find pivot
		maxRow := col
		maxVal := math.Abs(aug[col*(n+1)+col])
		for row := col + 1; row < n; row++ {
			v := math.Abs(aug[row*(n+1)+col])
			if v > maxVal {
				maxVal = v
				maxRow = row
			}
		}

		// Swap rows
		if maxRow != col {
			for j := 0; j <= n; j++ {
				aug[col*(n+1)+j], aug[maxRow*(n+1)+j] = aug[maxRow*(n+1)+j], aug[col*(n+1)+j]
			}
		}

		pivot := aug[col*(n+1)+col]
		if math.Abs(pivot) < 1e-15 {
			continue // singular — skip
		}

		// Eliminate below
		for row := col + 1; row < n; row++ {
			factor := aug[row*(n+1)+col] / pivot
			for j := col; j <= n; j++ {
				aug[row*(n+1)+j] -= factor * aug[col*(n+1)+j]
			}
		}
	}

	// Back substitution
	x := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		if math.Abs(aug[i*(n+1)+i]) < 1e-15 {
			x[i] = 0
			continue
		}
		x[i] = aug[i*(n+1)+n]
		for j := i + 1; j < n; j++ {
			x[i] -= aug[i*(n+1)+j] * x[j]
		}
		x[i] /= aug[i*(n+1)+i]
	}

	return x
}

// FitTransform fits and transforms in one step.
func (imp *IterativeImputer) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := imp.Fit(X, y...); err != nil {
		return nil, err
	}
	return imp.Transform(X)
}

// FeatureNamesOut returns input feature names unchanged.
func (imp *IterativeImputer) FeatureNamesOut() ([]string, error) {
	if !imp.fitted {
		return nil, base.ErrNotFitted("IterativeImputer")
	}
	names := make([]string, imp.nFeatures)
	for i := range names {
		names[i] = "x" + itoa(i)
	}
	return names, nil
}

type iterativeImputerJSON struct {
	MaxIter     int       `json:"max_iter"`
	Tol         float64   `json:"tol"`
	InitialFill []float64 `json:"initial_fill"`
	NFeatures   int       `json:"n_features"`
	Fitted      bool      `json:"fitted"`
}

func (imp *IterativeImputer) MarshalJSON() ([]byte, error) {
	return json.Marshal(iterativeImputerJSON{
		MaxIter: imp.maxIter, Tol: imp.tol,
		InitialFill: imp.initialFill, NFeatures: imp.nFeatures, Fitted: imp.fitted,
	})
}

func (imp *IterativeImputer) UnmarshalJSON(data []byte) error {
	var v iterativeImputerJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	imp.maxIter = v.MaxIter
	imp.tol = v.Tol
	imp.initialFill = v.InitialFill
	imp.nFeatures = v.NFeatures
	imp.fitted = v.Fitted
	return nil
}
