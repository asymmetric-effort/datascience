//go:build unit

package chart

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/scale"
)

func TestLabelsOverlap_NoOverlap(t *testing.T) {
	ticks := []scale.Tick{
		{Position: 0, Label: "A"},
		{Position: 100, Label: "B"},
		{Position: 200, Label: "C"},
	}
	if labelsOverlap(ticks, 12) {
		t.Error("widely spaced labels should not overlap")
	}
}

func TestLabelsOverlap_Overlap(t *testing.T) {
	ticks := []scale.Tick{
		{Position: 0, Label: "Very Long Label One"},
		{Position: 20, Label: "Very Long Label Two"},
		{Position: 40, Label: "Very Long Label Three"},
	}
	if !labelsOverlap(ticks, 12) {
		t.Error("tightly spaced long labels should overlap")
	}
}

func TestLabelsOverlap_SingleTick(t *testing.T) {
	ticks := []scale.Tick{{Position: 0, Label: "Only"}}
	if labelsOverlap(ticks, 12) {
		t.Error("single tick should not overlap")
	}
}

func TestLabelsOverlap_Empty(t *testing.T) {
	if labelsOverlap(nil, 12) {
		t.Error("empty ticks should not overlap")
	}
}
