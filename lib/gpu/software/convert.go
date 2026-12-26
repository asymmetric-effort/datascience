package software

// f64to32 converts float64 slice to float32, simulating GPU precision loss.
func f64to32(src []float64) []float32 {
	dst := make([]float32, len(src))
	for i, v := range src {
		dst[i] = float32(v)
	}
	return dst
}

// f32to64 converts float32 slice back to float64 for the Go interface.
func f32to64(src []float32) []float64 {
	dst := make([]float64, len(src))
	for i, v := range src {
		dst[i] = float64(v)
	}
	return dst
}
