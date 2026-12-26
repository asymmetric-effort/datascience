package gpu

import (
	"errors"
	"fmt"
	"math"
)

// streamFactor is a FactorData whose values live on a stream.
type streamFactor struct {
	vars  []string
	shape []int
	buf   Buffer
}

// VariableElimination computes the distribution StreamVE describes, on b's
// device if the job is large enough to be faster there and on the CPU if not.
func VariableElimination(b Backend, factors []FactorData, queryVars, elimVars []string, evidence map[string]int) ([]float64, error) {
	s, err := OpenStream(b, eliminationWork(factors, elimVars, evidence))
	if err != nil {
		return nil, err
	}
	defer s.Close()
	return StreamVE(s, factors, queryVars, elimVars, evidence)
}

// eliminationWork estimates the elements StreamVE will process by replaying
// the elimination on shapes alone. Malformed factors are left for StreamVE to
// report.
func eliminationWork(factors []FactorData, elimVars []string, evidence map[string]int) int {
	const limit = math.MaxInt32
	total := 0
	size := func(f map[string]int) int {
		n := 1
		for _, card := range f {
			if card > 0 {
				n = min(n*min(card, limit), limit)
			}
		}
		return n
	}
	// merge multiplies factors together, counting each product.
	merge := func(fs []map[string]int) map[string]int {
		out := map[string]int{}
		for i, f := range fs {
			for v, card := range f {
				out[v] = card
			}
			if i > 0 {
				total = min(total+size(out), limit)
			}
		}
		return out
	}

	work := make([]map[string]int, 0, len(factors))
	for _, f := range factors {
		vars := map[string]int{}
		for i, v := range f.Variables {
			if _, seen := evidence[v]; !seen && i < len(f.Shape) {
				vars[v] = f.Shape[i]
			}
		}
		work = append(work, vars)
	}
	for _, v := range elimVars {
		var with, rest []map[string]int
		for _, f := range work {
			if _, ok := f[v]; ok {
				with = append(with, f)
			} else {
				rest = append(rest, f)
			}
		}
		if len(with) == 0 {
			continue
		}
		product := merge(with)
		total = min(total+size(product), limit)
		delete(product, v)
		work = append(rest, product)
	}
	merge(work)
	return total
}

// StreamVE runs variable elimination with every intermediate factor kept on
// the stream's device; only the inputs and the final distribution are copied.
//
// It returns the normalized joint distribution over queryVars, in row-major
// order with axes in the order queryVars lists them. Every variable must be a
// query variable, eliminated, or observed in evidence.
func StreamVE(s Stream, factors []FactorData, queryVars, elimVars []string, evidence map[string]int) ([]float64, error) {
	if len(factors) == 0 {
		return nil, errors.New("gpu: no factors provided")
	}
	var live []Buffer
	defer func() {
		for _, b := range live {
			s.Release(b)
		}
	}()
	keep := func(b Buffer, err error) (Buffer, error) {
		if err == nil {
			live = append(live, b)
		}
		return b, err
	}

	card := map[string]int{}
	work := make([]streamFactor, 0, len(factors))
	for _, f := range factors {
		size, err := shapeSize(f.Shape)
		if err != nil {
			return nil, err
		}
		if len(f.Variables) != len(f.Shape) || size != len(f.Values) {
			return nil, fmt.Errorf("%w: factor %v has shape %v and %d values", ErrShape, f.Variables, f.Shape, len(f.Values))
		}
		for i, v := range f.Variables {
			if c, ok := card[v]; ok && c != f.Shape[i] || indexOf(f.Variables[:i], v) >= 0 {
				return nil, fmt.Errorf("%w: variable %q is repeated or has inconsistent cardinality", ErrShape, v)
			}
			card[v] = f.Shape[i]
		}
		buf, err := keep(s.Upload(f.Values))
		if err != nil {
			return nil, err
		}
		sf := streamFactor{vars: f.Variables, shape: f.Shape, buf: buf}
		if sf, err = sf.observe(s, evidence, keep); err != nil {
			return nil, err
		}
		work = append(work, sf)
	}

	for _, v := range elimVars {
		var product *streamFactor
		rest := make([]streamFactor, 0, len(work))
		for _, f := range work {
			if indexOf(f.vars, v) < 0 {
				rest = append(rest, f)
				continue
			}
			if product == nil {
				product = &f
				continue
			}
			p, err := product.multiply(s, f, keep)
			if err != nil {
				return nil, err
			}
			product = &p
		}
		if product == nil {
			continue
		}
		axis := indexOf(product.vars, v)
		buf, err := keep(s.ReduceAxis(ReduceSum, product.buf, product.shape, axis))
		if err != nil {
			return nil, err
		}
		work = append(rest, streamFactor{removeString(product.vars, axis), removeInt(product.shape, axis), buf})
	}

	joint := work[0]
	for _, f := range work[1:] {
		var err error
		if joint, err = joint.multiply(s, f, keep); err != nil {
			return nil, err
		}
	}

	// Reorder the axes to match queryVars.
	if len(joint.vars) != len(queryVars) {
		return nil, fmt.Errorf("gpu: elimination left %v, want query %v", joint.vars, queryVars)
	}
	strides := computeStrides(joint.shape)
	shape := make([]int, len(queryVars))
	order := make([]int, len(queryVars))
	for i, v := range queryVars {
		axis := indexOf(joint.vars, v)
		if axis < 0 || indexOf(queryVars[:i], v) >= 0 {
			return nil, fmt.Errorf("gpu: elimination left %v, want query %v", joint.vars, queryVars)
		}
		shape[i], order[i] = joint.shape[axis], strides[axis]
	}
	ordered, err := keep(s.Gather(joint.buf, 0, shape, order))
	if err != nil {
		return nil, err
	}
	dist, err := keep(StreamNormalize(s, ordered))
	if err != nil {
		return nil, err
	}
	return s.Download(dist)
}

type keepFunc func(Buffer, error) (Buffer, error)

// observe fixes every variable present in evidence.
func (f streamFactor) observe(s Stream, evidence map[string]int, keep keepFunc) (streamFactor, error) {
	strides := computeStrides(f.shape)
	out := streamFactor{}
	var kept []int
	offset := 0
	for i, v := range f.vars {
		val, seen := evidence[v]
		if !seen {
			out.vars = append(out.vars, v)
			out.shape = append(out.shape, f.shape[i])
			kept = append(kept, strides[i])
			continue
		}
		if val < 0 || val >= f.shape[i] {
			return f, fmt.Errorf("gpu: evidence %s=%d is outside [0, %d)", v, val, f.shape[i])
		}
		offset += val * strides[i]
	}
	if len(kept) == len(f.vars) {
		return f, nil
	}
	var err error
	out.buf, err = keep(s.Gather(f.buf, offset, out.shape, kept))
	return out, err
}

// multiply returns the product of two factors aligned on shared variables.
func (f streamFactor) multiply(s Stream, g streamFactor, keep keepFunc) (streamFactor, error) {
	out := streamFactor{
		vars:  append([]string(nil), f.vars...),
		shape: append([]int(nil), f.shape...),
	}
	for i, v := range g.vars {
		if indexOf(out.vars, v) < 0 {
			out.vars = append(out.vars, v)
			out.shape = append(out.shape, g.shape[i])
		}
	}
	// Axes a factor does not have get stride 0, which broadcasts it.
	align := func(h streamFactor) []int {
		own := computeStrides(h.shape)
		strides := make([]int, len(out.vars))
		for i, v := range out.vars {
			if axis := indexOf(h.vars, v); axis >= 0 {
				strides[i] = own[axis]
			}
		}
		return strides
	}
	var err error
	out.buf, err = keep(s.MulStrided(f.buf, align(f), g.buf, align(g), out.shape))
	return out, err
}

func removeInt(s []int, index int) []int {
	return append(append([]int(nil), s[:index]...), s[index+1:]...)
}
