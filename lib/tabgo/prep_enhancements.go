package tabgo

import (
	"math"
	"sort"
)

// FillNAForward propagates the last valid (non-nil, non-NaN) value forward
// through NaN/nil gaps in each column. Leading NaN/nil values (before any
// valid value) are left as-is.
func (df *DataFrame) FillNAForward() *DataFrame {
	cols := df.Columns()
	newCols := make(map[string]*Series, len(cols))

	for _, colName := range cols {
		series := df.Column(colName)
		vals := series.Values()
		out := make([]any, len(vals))
		var lastValid any

		for i, v := range vals {
			if isNA(v) {
				out[i] = lastValid // nil if no valid seen yet
			} else {
				out[i] = v
				lastValid = v
			}
		}
		newCols[colName] = NewSeries(colName, out)
	}

	return NewDataFrame(newCols)
}

// FillNABackward propagates the next valid (non-nil, non-NaN) value backward
// through NaN/nil gaps in each column. Trailing NaN/nil values (after the last
// valid value) are left as-is.
func (df *DataFrame) FillNABackward() *DataFrame {
	cols := df.Columns()
	newCols := make(map[string]*Series, len(cols))

	for _, colName := range cols {
		series := df.Column(colName)
		vals := series.Values()
		n := len(vals)
		out := make([]any, n)
		var nextValid any

		for i := n - 1; i >= 0; i-- {
			if isNA(vals[i]) {
				out[i] = nextValid
			} else {
				out[i] = vals[i]
				nextValid = vals[i]
			}
		}
		newCols[colName] = NewSeries(colName, out)
	}

	return NewDataFrame(newCols)
}

// Interpolate fills NaN/nil values via interpolation. Supported methods:
// "linear" (default) — linear interpolation between surrounding valid values.
// "nearest" — fill with the nearest valid value.
func (df *DataFrame) Interpolate(method string) *DataFrame {
	if method == "" {
		method = "linear"
	}

	cols := df.Columns()
	newCols := make(map[string]*Series, len(cols))

	for _, colName := range cols {
		series := df.Column(colName)
		floats := series.Float64()
		out := make([]any, len(floats))

		switch method {
		case "nearest":
			for i, v := range floats {
				if !math.IsNaN(v) {
					out[i] = v
					continue
				}
				// Find nearest non-NaN
				bestDist := math.MaxFloat64
				bestVal := math.NaN()
				for j, u := range floats {
					if !math.IsNaN(u) {
						dist := math.Abs(float64(j - i))
						if dist < bestDist {
							bestDist = dist
							bestVal = u
						}
					}
				}
				out[i] = bestVal
			}
		default: // linear
			for i, v := range floats {
				if !math.IsNaN(v) {
					out[i] = v
					continue
				}
				// Find previous and next non-NaN
				prevIdx, nextIdx := -1, -1
				for j := i - 1; j >= 0; j-- {
					if !math.IsNaN(floats[j]) {
						prevIdx = j
						break
					}
				}
				for j := i + 1; j < len(floats); j++ {
					if !math.IsNaN(floats[j]) {
						nextIdx = j
						break
					}
				}
				if prevIdx >= 0 && nextIdx >= 0 {
					// Linear interpolation
					frac := float64(i-prevIdx) / float64(nextIdx-prevIdx)
					out[i] = floats[prevIdx] + frac*(floats[nextIdx]-floats[prevIdx])
				} else if prevIdx >= 0 {
					out[i] = floats[prevIdx] // forward fill
				} else if nextIdx >= 0 {
					out[i] = floats[nextIdx] // backward fill
				} else {
					out[i] = math.NaN() // all NaN
				}
			}
		}
		newCols[colName] = NewSeries(colName, out)
	}

	return NewDataFrame(newCols)
}

// GetDummies creates binary indicator columns for the specified categorical
// columns. Each unique value becomes a new column named "origCol_value".
// The original column is removed.
func (df *DataFrame) GetDummies(cols []string) *DataFrame {
	newCols := make(map[string]*Series)

	// Copy non-dummy columns
	dummySet := make(map[string]bool, len(cols))
	for _, c := range cols {
		dummySet[c] = true
	}
	for _, colName := range df.Columns() {
		if !dummySet[colName] {
			newCols[colName] = df.Column(colName)
		}
	}

	// Create dummy columns
	nRows := df.Len()
	for _, colName := range cols {
		series := df.Column(colName)
		vals := series.Values()

		// Find unique values (sorted for determinism)
		uniqueMap := make(map[string]bool)
		for _, v := range vals {
			s := valToString(v)
			uniqueMap[s] = true
		}
		uniqueVals := make([]string, 0, len(uniqueMap))
		for s := range uniqueMap {
			uniqueVals = append(uniqueVals, s)
		}
		sort.Strings(uniqueVals)

		// Create a binary column per unique value
		for _, uv := range uniqueVals {
			dummyName := colName + "_" + uv
			dummyVals := make([]any, nRows)
			for i, v := range vals {
				if valToString(v) == uv {
					dummyVals[i] = 1.0
				} else {
					dummyVals[i] = 0.0
				}
			}
			newCols[dummyName] = NewSeries(dummyName, dummyVals)
		}
	}

	return NewDataFrame(newCols)
}

// Cut bins a continuous column into equal-width intervals.
// Returns a new DataFrame with the specified column replaced by bin labels.
func (df *DataFrame) Cut(col string, bins int) *DataFrame {
	series := df.Column(col)
	floats := series.Float64()

	minVal, maxVal := floats[0], floats[0]
	for _, v := range floats {
		if !math.IsNaN(v) {
			if v < minVal {
				minVal = v
			}
			if v > maxVal {
				maxVal = v
			}
		}
	}

	step := (maxVal - minVal) / float64(bins)
	nRows := len(floats)
	out := make([]any, nRows)
	for i, v := range floats {
		if math.IsNaN(v) {
			out[i] = nil
			continue
		}
		if step == 0 {
			out[i] = 0.0 // all values identical → all in bin 0
			continue
		}
		bin := int((v - minVal) / step)
		if bin >= bins {
			bin = bins - 1
		}
		out[i] = float64(bin)
	}

	newCols := make(map[string]*Series)
	for _, colName := range df.Columns() {
		if colName == col {
			newCols[colName] = NewSeries(colName, out)
		} else {
			newCols[colName] = df.Column(colName)
		}
	}
	return NewDataFrame(newCols)
}

// Qcut bins a continuous column into equal-frequency (quantile) intervals.
func (df *DataFrame) Qcut(col string, q int) *DataFrame {
	series := df.Column(col)
	floats := series.Float64()
	n := len(floats)

	// Sort indices by value for quantile assignment
	type idxVal struct {
		idx int
		val float64
	}
	sorted := make([]idxVal, 0, n)
	for i, v := range floats {
		if !math.IsNaN(v) {
			sorted = append(sorted, idxVal{i, v})
		}
	}
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].val < sorted[j].val
	})

	out := make([]any, n)
	for i := range out {
		out[i] = nil // default for NaN
	}
	nValid := len(sorted)
	for rank, sv := range sorted {
		bin := rank * q / nValid
		if bin >= q {
			bin = q - 1
		}
		out[sv.idx] = float64(bin)
	}

	newCols := make(map[string]*Series)
	for _, colName := range df.Columns() {
		if colName == col {
			newCols[colName] = NewSeries(colName, out)
		} else {
			newCols[colName] = df.Column(colName)
		}
	}
	return NewDataFrame(newCols)
}

// SortValuesMulti sorts the DataFrame by multiple columns.
// cols specifies the column names in priority order.
// ascending specifies the sort direction for each column.
func (df *DataFrame) SortValuesMulti(cols []string, ascending []bool) *DataFrame {
	nRows := df.Len()
	indices := make([]int, nRows)
	for i := range indices {
		indices[i] = i
	}

	// Pre-extract column float values for comparison
	colFloats := make([][]float64, len(cols))
	for i, colName := range cols {
		colFloats[i] = df.Column(colName).Float64()
	}

	// Sort indices
	sort.SliceStable(indices, func(a, b int) bool {
		for k := 0; k < len(cols); k++ {
			va, vb := colFloats[k][indices[a]], colFloats[k][indices[b]]
			if va == vb {
				continue
			}
			if ascending[k] {
				return va < vb
			}
			return va > vb
		}
		return false
	})

	// Build sorted DataFrame
	newCols := make(map[string]*Series)
	for _, colName := range df.Columns() {
		vals := df.Column(colName).Values()
		sorted := make([]any, nRows)
		for i, idx := range indices {
			sorted[i] = vals[idx]
		}
		newCols[colName] = NewSeries(colName, sorted)
	}
	return NewDataFrame(newCols)
}

// Mode returns the most frequent value in the Series.
// If there are ties, returns the smallest value (for numeric) or
// first alphabetically (for strings).
func (s *Series) Mode() any {
	if s.Len() == 0 {
		return nil
	}

	counts := make(map[any]int)
	for _, v := range s.values {
		if v != nil {
			counts[v]++
		}
	}

	if len(counts) == 0 {
		return nil
	}

	var bestVal any
	bestCount := 0
	for v, c := range counts {
		if c > bestCount {
			bestCount = c
			bestVal = v
		} else if c == bestCount && bestVal != nil {
			// Tiebreaker: smaller value
			switch bv := bestVal.(type) {
			case float64:
				if fv, ok := v.(float64); ok && fv < bv {
					bestVal = v
				}
			case int:
				if iv, ok := v.(int); ok && iv < bv {
					bestVal = v
				}
			case string:
				if sv, ok := v.(string); ok && sv < bv {
					bestVal = v
				}
			}
		}
	}

	return bestVal
}

// isNA checks if a value is nil or NaN.
func isNA(v any) bool {
	if v == nil {
		return true
	}
	if f, ok := v.(float64); ok && math.IsNaN(f) {
		return true
	}
	return false
}

// valToString converts any value to a string for dummy column naming.
func valToString(v any) string {
	if v == nil {
		return "<nil>"
	}
	switch val := v.(type) {
	case string:
		return val
	case float64:
		if val == math.Trunc(val) {
			return itoa(int(val))
		}
		return ftoa(val)
	case int:
		return itoa(val)
	default:
		return "<unknown>"
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := false
	if n < 0 {
		neg = true
		n = -n
	}
	digits := make([]byte, 0, 10)
	for n > 0 {
		digits = append(digits, byte('0'+n%10))
		n /= 10
	}
	if neg {
		digits = append(digits, '-')
	}
	for i, j := 0, len(digits)-1; i < j; i, j = i+1, j-1 {
		digits[i], digits[j] = digits[j], digits[i]
	}
	return string(digits)
}

func ftoa(f float64) string {
	// Simple float to string
	s := ""
	if f < 0 {
		s = "-"
		f = -f
	}
	intPart := int(f)
	fracPart := f - float64(intPart)
	s += itoa(intPart) + "."
	for i := 0; i < 6; i++ {
		fracPart *= 10
		d := int(fracPart)
		s += string(rune('0' + d))
		fracPart -= float64(d)
	}
	return s
}
