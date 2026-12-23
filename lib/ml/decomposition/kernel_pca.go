package decomposition

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// KernelPCA performs kernel principal component analysis.
// Supported kernels: "linear", "rbf", "poly".
type KernelPCA struct {
	NComponents int
	Kernel      string  // "linear", "rbf", "poly"
	Gamma       float64 // RBF/poly parameter; 0 means auto (1/n_features)
	Degree      int     // polynomial degree (default 3)
	Coef0       float64 // poly bias term (default 1.0)
	NIter       int     // Jacobi iterations (default 100)

	alphas    *numgo.NDArray // eigenvectors of centred K (shape: n_samples × n_components)
	lambdas   []float64      // eigenvalues (length n_components)
	XTrain    *numgo.NDArray // training data needed for Transform
	kColMeans []float64      // per-column mean of K_train for centering
	kMean     float64        // grand mean of K_train for centering
	nFeatures int
	nTrain    int
	fitted    bool
}

// NewKernelPCA creates a KernelPCA with default parameters.
func NewKernelPCA(nComponents int) *KernelPCA {
	return &KernelPCA{
		NComponents: nComponents,
		Kernel:      "rbf",
		Degree:      3,
		Coef0:       1.0,
		NIter:       100,
	}
}

// WithKernel sets the kernel type.
func (k *KernelPCA) WithKernel(kernel string) *KernelPCA {
	k.Kernel = kernel
	return k
}

// WithGamma sets the gamma parameter for RBF/poly kernels.
func (k *KernelPCA) WithGamma(gamma float64) *KernelPCA {
	k.Gamma = gamma
	return k
}

// WithDegree sets the polynomial degree.
func (k *KernelPCA) WithDegree(d int) *KernelPCA {
	k.Degree = d
	return k
}

// WithCoef0 sets the polynomial bias term.
func (k *KernelPCA) WithCoef0(c float64) *KernelPCA {
	k.Coef0 = c
	return k
}

// Fit computes the kernel matrix, centres it, and performs eigendecomposition.
func (k *KernelPCA) Fit(X, _ *numgo.NDArray) error {
	if err := base.ValidateInput(X, nil); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) < 2 {
		return &base.InvalidInputError{Msg: "KernelPCA requires 2D input"}
	}
	nSamples, nFeats := shape[0], shape[1]
	k.nFeatures = nFeats
	k.nTrain = nSamples
	k.XTrain = X

	gamma := k.Gamma
	if gamma == 0 {
		gamma = 1.0 / float64(nFeats)
	}

	// Build kernel matrix K (n × n).
	K := k.buildKernelMatrix(X, X, gamma)

	// Centre the kernel matrix.
	Kc, colMeans, mean := centerKernel(K, nSamples)
	k.kColMeans = colMeans
	k.kMean = mean

	// Eigendecomposition of centred K.
	eigvals, eigvecs, err := jacobiEig(Kc, k.NIter)
	if err != nil {
		return fmt.Errorf("kernel_pca: eigendecomposition: %w", err)
	}

	// Sort descending.
	idx := argsortDesc(eigvals)

	nComp := k.NComponents
	if nComp > nSamples {
		nComp = nSamples
	}
	k.NComponents = nComp

	k.lambdas = make([]float64, nComp)
	alphaData := make([]float64, nSamples*nComp)
	for i := 0; i < nComp; i++ {
		ei := idx[i]
		lam := eigvals[ei]
		k.lambdas[i] = lam
		if lam > 1e-12 {
			scale := 1.0 / math.Sqrt(lam)
			for r := 0; r < nSamples; r++ {
				alphaData[r*nComp+i] = eigvecs[r][ei] * scale
			}
		}
	}
	k.alphas = numgo.NewNDArray([]int{nSamples, nComp}, alphaData)
	k.fitted = true
	return nil
}

// Transform projects X onto the kernel principal components.
func (kpca *KernelPCA) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !kpca.fitted {
		return nil, &base.NotFittedError{Name: "KernelPCA"}
	}
	nTest := X.Shape()[0]
	gamma := kpca.Gamma
	if gamma == 0 {
		gamma = 1.0 / float64(kpca.nFeatures)
	}

	// Build K_test: shape (n_test, n_train).
	Kt := kpca.buildKernelMatrix(X, kpca.XTrain, gamma)

	// Centre: K_tc = K_t - K_t.mean(axis=1, keepdims=True) - colMeans + grandMean
	KtData := Kt.Data()
	KtcData := make([]float64, nTest*kpca.nTrain)
	for i := 0; i < nTest; i++ {
		rowMean := 0.0
		for j := 0; j < kpca.nTrain; j++ {
			rowMean += KtData[i*kpca.nTrain+j]
		}
		rowMean /= float64(kpca.nTrain)
		for j := 0; j < kpca.nTrain; j++ {
			KtcData[i*kpca.nTrain+j] = KtData[i*kpca.nTrain+j] - rowMean - kpca.kColMeans[j] + kpca.kMean
		}
	}
	Ktc := numgo.NewNDArray([]int{nTest, kpca.nTrain}, KtcData)

	// Project: Ktc @ alphas (shape: n_test × n_components).
	return numgo.Matmul(Ktc, kpca.alphas)
}

// FitTransform fits and transforms in one step.
func (k *KernelPCA) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	if err := k.Fit(X, y); err != nil {
		return nil, err
	}
	return k.Transform(X)
}

// buildKernelMatrix computes K[i,j] = kernel(A[i,:], B[j,:]) for all i,j.
func (k *KernelPCA) buildKernelMatrix(A, B *numgo.NDArray, gamma float64) *numgo.NDArray {
	nA := A.Shape()[0]
	nB := B.Shape()[0]
	nF := A.Shape()[1]
	aData := A.Data()
	bData := B.Data()
	kData := make([]float64, nA*nB)

	for i := 0; i < nA; i++ {
		for j := 0; j < nB; j++ {
			kData[i*nB+j] = k.kernelFunc(aData[i*nF:(i+1)*nF], bData[j*nF:(j+1)*nF], gamma)
		}
	}
	return numgo.NewNDArray([]int{nA, nB}, kData)
}

// kernelFunc computes the kernel value for two feature vectors.
func (k *KernelPCA) kernelFunc(a, b []float64, gamma float64) float64 {
	switch k.Kernel {
	case "rbf":
		sq := 0.0
		for i := range a {
			d := a[i] - b[i]
			sq += d * d
		}
		return math.Exp(-gamma * sq)
	case "poly":
		dot := 0.0
		for i := range a {
			dot += a[i] * b[i]
		}
		return math.Pow(gamma*dot+k.Coef0, float64(k.Degree))
	default: // "linear"
		dot := 0.0
		for i := range a {
			dot += a[i] * b[i]
		}
		return dot
	}
}

// centerKernel centres the kernel matrix K in feature space.
// Returns centred K, column means, and grand mean.
func centerKernel(K *numgo.NDArray, n int) (*numgo.NDArray, []float64, float64) {
	kData := K.Data()
	colMeans := make([]float64, n)
	for j := 0; j < n; j++ {
		for i := 0; i < n; i++ {
			colMeans[j] += kData[i*n+j]
		}
		colMeans[j] /= float64(n)
	}
	grandMean := 0.0
	for _, v := range colMeans {
		grandMean += v
	}
	grandMean /= float64(n)

	kcData := make([]float64, n*n)
	for i := 0; i < n; i++ {
		rowMean := 0.0
		for j := 0; j < n; j++ {
			rowMean += kData[i*n+j]
		}
		rowMean /= float64(n)
		for j := 0; j < n; j++ {
			kcData[i*n+j] = kData[i*n+j] - rowMean - colMeans[j] + grandMean
		}
	}
	return numgo.NewNDArray([]int{n, n}, kcData), colMeans, grandMean
}

// GetParams returns hyperparameters.
func (k *KernelPCA) GetParams() map[string]any {
	return map[string]any{
		"n_components": k.NComponents,
		"kernel":       k.Kernel,
		"gamma":        k.Gamma,
		"degree":       k.Degree,
		"coef0":        k.Coef0,
	}
}

// SetParams sets hyperparameters.
func (k *KernelPCA) SetParams(params map[string]any) error {
	if v, ok := params["n_components"]; ok {
		if n, ok := v.(int); ok {
			k.NComponents = n
		}
	}
	if v, ok := params["kernel"]; ok {
		if s, ok := v.(string); ok {
			if s != "linear" && s != "rbf" && s != "poly" {
				return fmt.Errorf("kernel_pca: unknown kernel %q", s)
			}
			k.Kernel = s
		}
	}
	if v, ok := params["gamma"]; ok {
		if f, ok := v.(float64); ok {
			k.Gamma = f
		}
	}
	if v, ok := params["degree"]; ok {
		if n, ok := v.(int); ok {
			k.Degree = n
		}
	}
	if v, ok := params["coef0"]; ok {
		if f, ok := v.(float64); ok {
			k.Coef0 = f
		}
	}
	return nil
}

// --- JSON serialization ---

type kernelPCAState struct {
	NComponents int       `json:"n_components"`
	Kernel      string    `json:"kernel"`
	Gamma       float64   `json:"gamma"`
	Degree      int       `json:"degree"`
	Coef0       float64   `json:"coef0"`
	NIter       int       `json:"n_iter"`
	AlphasShape []int     `json:"alphas_shape"`
	AlphasData  []float64 `json:"alphas_data"`
	Lambdas     []float64 `json:"lambdas"`
	XTrainShape []int     `json:"xtrain_shape"`
	XTrainData  []float64 `json:"xtrain_data"`
	KColMeans   []float64 `json:"k_col_means"`
	KMean       float64   `json:"k_mean"`
	NFeatures   int       `json:"n_features"`
	NTrain      int       `json:"n_train"`
	Fitted      bool      `json:"fitted"`
}

// MarshalJSON serializes the KernelPCA.
func (k *KernelPCA) MarshalJSON() ([]byte, error) {
	s := kernelPCAState{
		NComponents: k.NComponents,
		Kernel:      k.Kernel,
		Gamma:       k.Gamma,
		Degree:      k.Degree,
		Coef0:       k.Coef0,
		NIter:       k.NIter,
		Lambdas:     k.lambdas,
		KColMeans:   k.kColMeans,
		KMean:       k.kMean,
		NFeatures:   k.nFeatures,
		NTrain:      k.nTrain,
		Fitted:      k.fitted,
	}
	if k.alphas != nil {
		s.AlphasShape = k.alphas.Shape()
		s.AlphasData = k.alphas.Data()
	}
	if k.XTrain != nil {
		s.XTrainShape = k.XTrain.Shape()
		s.XTrainData = k.XTrain.Data()
	}
	return json.Marshal(s)
}

// UnmarshalJSON deserializes the KernelPCA.
func (k *KernelPCA) UnmarshalJSON(data []byte) error {
	var s kernelPCAState
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	k.NComponents = s.NComponents
	k.Kernel = s.Kernel
	k.Gamma = s.Gamma
	k.Degree = s.Degree
	k.Coef0 = s.Coef0
	k.NIter = s.NIter
	k.lambdas = s.Lambdas
	k.kColMeans = s.KColMeans
	k.kMean = s.KMean
	k.nFeatures = s.NFeatures
	k.nTrain = s.NTrain
	k.fitted = s.Fitted
	if len(s.AlphasShape) > 0 {
		k.alphas = numgo.NewNDArray(s.AlphasShape, s.AlphasData)
	}
	if len(s.XTrainShape) > 0 {
		k.XTrain = numgo.NewNDArray(s.XTrainShape, s.XTrainData)
	}
	return nil
}

// --- Interface assertions ---

var _ base.Estimator = (*KernelPCA)(nil)
var _ base.Transformer = (*KernelPCA)(nil)
