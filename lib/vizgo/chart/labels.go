package chart

import "github.com/asymmetric-effort/datascience/lib/vizgo/scale"

// labelsOverlap returns true if adjacent tick labels would overlap
// based on estimated character width at the given font size.
func labelsOverlap(ticks []scale.Tick, fontSize float64) bool {
	if len(ticks) < 2 {
		return false
	}
	// Estimate character width as ~0.6 × font size
	charW := fontSize * 0.6
	for i := 1; i < len(ticks); i++ {
		gap := ticks[i].Position - ticks[i-1].Position
		prevLabelW := float64(len(ticks[i-1].Label)) * charW
		currLabelW := float64(len(ticks[i].Label)) * charW
		// Labels overlap if the midpoints are closer than half the combined width
		if gap < (prevLabelW+currLabelW)/2 {
			return true
		}
	}
	return false
}
