// Package decomposition provides matrix decomposition algorithms including
// Non-negative Matrix Factorization (NMF) and related methods.
package decomposition

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

const nmfEps = 1e-10 // small constant to avoid division by zero

// NMF (Non-negative Matrix Factorization) decomposes a non-negative matrix X
// (n×p) into two non-negative factor matrices W (n×k) and H (k×p) such that
// X ≈ W @ H.  The factorisation is found via Lee & Seung multiplicative update
// rules minimising the Frobenius reconstruction error.
//
// Update rules:
//
//	H ← H * (Wᵀ @ X) / (Wᵀ @ W @ H + ε)
//	W ← W * (X @ Hᵀ) / (W @ H @ Hᵀ + ε)
type NMF struct {
	// Hyperparameters
	NComponents int     // number of latent components k
	MaxIter     int     // maximum multiplicative update iterations (default 200)
	Tol         float64 // convergence tolerance on relative change (default 1e-4)
	RandomState int64   // seed for random initialisation

	// Fitted matrices (row-major flat slices)
	w    []float64 // shape [nSamples, NComponents]  – after last Fit
	h    []float64 // shape [NComponents, nFeatures]
	nRow int       // number of rows in last fitted X
	nCol int       // number of columns in last fitted X

	reconstructionErr float64
	fitted            bool
}

// NewNMF returns an NMF with sensible defaults.
func NewNMF(nComponents int) *NMF {
	return &NMF{NComponents: nComponents, MaxIter: 200, Tol: 1e-4}
}

// --- Chainable setters -------------------------------------------------------

func (n *NMF) WithMaxIter(m int) *NMF       { n.MaxIter = m; return n }
func (n *NMF) WithTol(t float64) *NMF       { n.Tol = t; return n }
func (n *NMF) WithRandomState(s int64) *NMF { n.RandomState = s; return n }

// --- Accessors ---------------------------------------------------------------

// Components returns a copy of H (the basis matrix), shape [NComponents, nFeatures].
// Returns nil if not fitted.
func (n *NMF) Components() []float64 {
	if !n.fitted {
		return nil
	}
	out := make([]float64, len(n.h))
	copy(out, n.h)
	return out
}

// ReconstructionError returns the Frobenius norm ‖X - WH‖_F after the last Fit.
func (n *NMF) ReconstructionError() float64 { return n.reconstructionErr }

// --- GetParams / SetParams ---------------------------------------------------

// GetParams returns a map of hyperparameters.
func (n *NMF) GetParams() map[string]any {
	return map[string]any{
		"n_components": n.NComponents,
		"max_iter":     n.MaxIter,
		"tol":          n.Tol,
		"random_state": n.RandomState,
	}
}

// SetParams updates hyperparameters from the supplied map.
func (n *NMF) SetParams(params map[string]any) error {
	if v, ok := params["n_components"]; ok {
		switch k := v.(type) {
		case int:
			n.NComponents = k
		case float64:
			n.NComponents = int(k)
		default:
			return fmt.Errorf("nmf: n_components must be int, got %T", v)
		}
	}
	if v, ok := params["max_iter"]; ok {
		switch m := v.(type) {
		case int:
			n.MaxIter = m
		case float64:
			n.MaxIter = int(m)
		default:
			return fmt.Errorf("nmf: max_iter must be int, got %T", v)
		}
	}
	if v, ok := params["tol"]; ok {
		switch t := v.(type) {
		case float64:
			n.Tol = t
		case int:
			n.Tol = float64(t)
		default:
			return fmt.Errorf("nmf: tol must be float64, got %T", v)
		}
	}
	if v, ok := params["random_state"]; ok {
		switch s := v.(type) {
		case int64:
			n.RandomState = s
		case int:
			n.RandomState = int64(s)
		case float64:
			n.RandomState = int64(s)
		default:
			return fmt.Errorf("nmf: random_state must be int64, got %T", v)
		}
	}
	return nil
}

// --- Fit / Transform / FitTransform ------------------------------------------

// Fit learns the factorisation W, H from X (n×p).  y is ignored (API compat).
func (n *NMF) Fit(X, _ *numgo.NDArray) error {
	if X == nil {
		return &base.InvalidInputError{Msg: "X is nil"}
	}
	shape := X.Shape()
	if len(shape) < 2 {
		return &base.InvalidInputError{Msg: "X must be 2-D"}
	}
	nRow, nCol := shape[0], shape[1]
	k := n.NComponents
	if k <= 0 {
		return fmt.Errorf("nmf: NComponents must be > 0, got %d", k)
	}
	xData := X.Data()

	// validate non-negative
	for i, v := range xData {
		if v < 0 {
			return fmt.Errorf("nmf: X contains negative value %g at index %d", v, i)
		}
	}

	rng := rand.New(rand.NewSource(n.RandomState)) //nolint:gosec

	// random initialisation in (0, 1]
	w := make([]float64, nRow*k)
	h := make([]float64, k*nCol)
	for i := range w {
		w[i] = rng.Float64() + nmfEps
	}
	for i := range h {
		h[i] = rng.Float64() + nmfEps
	}

	// multiplicative updates
	prevErr := math.MaxFloat64
	for iter := 0; iter < n.MaxIter; iter++ {
		// H ← H * (Wᵀ X) / (Wᵀ W H + ε)
		//   numerator:   wtx[k×p]  = Wᵀ[k×n] @ X[n×p]
		//   denominator: wtwh[k×p] = Wᵀ[k×n] @ W[n×k] @ H[k×p]
		// Wᵀ @ X → k×p:  A=W(nRow×k) transposeA, B=X(nRow×nCol)
		wtx := matMul(w, xData, nRow, k, nRow, nCol, true, false)
		// Wᵀ @ W → k×k:  A=W(nRow×k) transposeA, B=W(nRow×k)
		wtw := matMul(w, w, nRow, k, nRow, k, true, false)
		// (WᵀW) @ H → k×p:  A=wtw(k×k), B=H(k×nCol)
		wtwh := matMul(wtw, h, k, k, k, nCol, false, false)
		for i := range h {
			h[i] *= wtx[i] / (wtwh[i] + nmfEps)
		}

		// W ← W * (X Hᵀ) / (W H Hᵀ + ε)
		//   numerator:   xht[n×k]  = X[n×p] @ Hᵀ[p×k]
		//   denominator: whht[n×k] = W[n×k] @ H[k×p] @ Hᵀ[p×k]
		// X @ Hᵀ → n×k:  A=X(nRow×nCol), B=H(k×nCol) transposeB
		xht := matMul(xData, h, nRow, nCol, k, nCol, false, true)
		// W @ H → n×p:   A=W(nRow×k), B=H(k×nCol)
		wh := matMul(w, h, nRow, k, k, nCol, false, false)
		// (WH) @ Hᵀ → n×k: A=wh(nRow×nCol), B=H(k×nCol) transposeB
		whht := matMul(wh, h, nRow, nCol, k, nCol, false, true)
		for i := range w {
			w[i] *= xht[i] / (whht[i] + nmfEps)
		}

		// compute reconstruction error and check convergence
		err := frobeniusError(xData, w, h, nRow, k, nCol)
		if iter > 0 && math.Abs(prevErr-err)/math.Max(prevErr, nmfEps) < n.Tol {
			break
		}
		prevErr = err
	}

	n.w = w
	n.h = h
	n.nRow = nRow
	n.nCol = nCol
	n.reconstructionErr = frobeniusError(xData, w, h, nRow, k, nCol)
	n.fitted = true
	return nil
}

// Transform projects X (m×p) onto the learned H basis, returning W̃ (m×k).
// Uses the same multiplicative update strategy with H fixed.
func (n *NMF) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !n.fitted {
		return nil, &base.NotFittedError{Name: "NMF"}
	}
	shape := X.Shape()
	if len(shape) < 2 {
		return nil, &base.InvalidInputError{Msg: "X must be 2-D"}
	}
	nRow, nCol := shape[0], shape[1]
	if nCol != n.nCol {
		return nil, fmt.Errorf("nmf: Transform: X has %d features, expected %d", nCol, n.nCol)
	}
	xData := X.Data()
	k := n.NComponents

	rng := rand.New(rand.NewSource(n.RandomState)) //nolint:gosec
	w := make([]float64, nRow*k)
	for i := range w {
		w[i] = rng.Float64() + nmfEps
	}

	for iter := 0; iter < n.MaxIter; iter++ {
		// X @ Hᵀ → nRow×k
		xht := matMul(xData, n.h, nRow, nCol, k, nCol, false, true)
		// W @ H → nRow×nCol
		wh := matMul(w, n.h, nRow, k, k, nCol, false, false)
		// (WH) @ Hᵀ → nRow×k
		whht := matMul(wh, n.h, nRow, nCol, k, nCol, false, true)
		prevW := make([]float64, len(w))
		copy(prevW, w)
		for i := range w {
			w[i] *= xht[i] / (whht[i] + nmfEps)
		}
		// check convergence
		diff := 0.0
		for i := range w {
			d := w[i] - prevW[i]
			diff += d * d
		}
		if math.Sqrt(diff) < n.Tol {
			break
		}
	}

	return numgo.NewNDArray([]int{nRow, k}, w), nil
}

// FitTransform fits the model to X and returns the transformed representation W.
func (n *NMF) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	if err := n.Fit(X, y); err != nil {
		return nil, err
	}
	return numgo.NewNDArray([]int{n.nRow, n.NComponents}, append([]float64(nil), n.w...)), nil
}

// --- JSON serialisation ------------------------------------------------------

type nmfState struct {
	NComponents int       `json:"n_components"`
	MaxIter     int       `json:"max_iter"`
	Tol         float64   `json:"tol"`
	RandomState int64     `json:"random_state"`
	W           []float64 `json:"w"`
	H           []float64 `json:"h"`
	NRow        int       `json:"n_row"`
	NCol        int       `json:"n_col"`
	RecErr      float64   `json:"rec_err"`
	Fitted      bool      `json:"fitted"`
}

// MarshalJSON serialises the fitted model.
func (n *NMF) MarshalJSON() ([]byte, error) {
	return json.Marshal(nmfState{
		NComponents: n.NComponents,
		MaxIter:     n.MaxIter,
		Tol:         n.Tol,
		RandomState: n.RandomState,
		W:           n.w,
		H:           n.h,
		NRow:        n.nRow,
		NCol:        n.nCol,
		RecErr:      n.reconstructionErr,
		Fitted:      n.fitted,
	})
}

// UnmarshalJSON deserialises the model.
func (n *NMF) UnmarshalJSON(data []byte) error {
	var s nmfState
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	n.NComponents = s.NComponents
	n.MaxIter = s.MaxIter
	n.Tol = s.Tol
	n.RandomState = s.RandomState
	n.w = s.W
	n.h = s.H
	n.nRow = s.NRow
	n.nCol = s.NCol
	n.reconstructionErr = s.RecErr
	n.fitted = s.Fitted
	return nil
}

// --- Interface assertions ----------------------------------------------------

var _ base.Estimator = (*NMF)(nil)
var _ base.Transformer = (*NMF)(nil)

// --- Matrix helpers (manual loops, no numgo.Matmul dependency) ---------------

// matMul computes one of four matrix products depending on the transpose flags.
// All matrices are stored in row-major (C) order.
//
//	transposeA=false, transposeB=false: C[m×n] = A[m×k] @ B[k×n]
//	transposeA=true,  transposeB=false: C[m×n] = Aᵀ[m×k] (A is k×m) @ B[k×n]  → m=aCols, k=aRows, n=bCols
//	transposeA=false, transposeB=true:  C[m×n] = A[m×k] @ Bᵀ[k×n] (B is n×k) → m=aRows, k=aCols, n=bRows
//
// Parameters:
//
//	a      – flat row-major slice for A (physical shape aRows×aCols)
//	b      – flat row-major slice for B (physical shape bRows×bCols)
//	aRows, aCols – physical dimensions of A
//	bRows, bCols – physical dimensions of B
func matMul(a, b []float64, aRows, aCols, bRows, bCols int, transposeA, transposeB bool) []float64 {
	// effective output dimensions
	var m, k, n int
	if transposeA {
		m, k = aCols, aRows // Aᵀ is aCols×aRows
	} else {
		m, k = aRows, aCols
	}
	if transposeB {
		n = bRows // Bᵀ is bCols×bRows; inner dim = bCols
	} else {
		n = bCols
	}

	c := make([]float64, m*n)
	for i := 0; i < m; i++ {
		for p := 0; p < k; p++ {
			var aVal float64
			if transposeA {
				aVal = a[p*aCols+i] // Aᵀ[i,p] = A[p,i]
			} else {
				aVal = a[i*aCols+p] // A[i,p]
			}
			for j := 0; j < n; j++ {
				var bVal float64
				if transposeB {
					bVal = b[j*bCols+p] // Bᵀ[p,j] = B[j,p]
				} else {
					bVal = b[p*bCols+j] // B[p,j]
				}
				c[i*n+j] += aVal * bVal
			}
		}
	}
	return c
}

// frobeniusError computes ‖X - WH‖_F.
// X: nRow×nCol; W: nRow×k; H: k×nCol.
func frobeniusError(x, w, h []float64, nRow, k, nCol int) float64 {
	sum := 0.0
	for i := 0; i < nRow; i++ {
		for j := 0; j < nCol; j++ {
			var approx float64
			for p := 0; p < k; p++ {
				approx += w[i*k+p] * h[p*nCol+j]
			}
			d := x[i*nCol+j] - approx
			sum += d * d
		}
	}
	return math.Sqrt(sum)
}
