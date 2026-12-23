package base

import (
	"strings"
	"testing"
)

func TestToMermaidBasic(t *testing.T) {
	d := NewDAG()
	d.AddNode("Rain")
	d.AddNode("Sprinkler")
	d.AddNode("Wet")
	d.AddEdge("Rain", "Wet")
	d.AddEdge("Sprinkler", "Wet")

	m := d.ToMermaid()
	if !strings.HasPrefix(m, "graph TD\n") {
		t.Error("should start with 'graph TD'")
	}
	if !strings.Contains(m, "Rain --> Wet") {
		t.Error("missing edge Rain --> Wet")
	}
	if !strings.Contains(m, "Sprinkler --> Wet") {
		t.Error("missing edge Sprinkler --> Wet")
	}
}

func TestToMermaidQuotedNames(t *testing.T) {
	d := NewDAG()
	d.AddNode("Wet Grass")
	d.AddNode("Rain")
	d.AddEdge("Rain", "Wet Grass")

	m := d.ToMermaid()
	if !strings.Contains(m, `"Wet Grass"`) {
		t.Error("node with space should be quoted")
	}
}

func TestToMermaidSpecialChars(t *testing.T) {
	d := NewDAG()
	d.AddNode("A&B")
	d.AddNode("C")
	d.AddEdge("A&B", "C")

	m := d.ToMermaid()
	if !strings.Contains(m, `"A&B"`) {
		t.Error("node with & should be quoted")
	}
}

func TestToMermaidIsolatedNode(t *testing.T) {
	d := NewDAG()
	d.AddNode("A")
	d.AddNode("B")
	d.AddNode("Isolated")
	d.AddEdge("A", "B")

	m := d.ToMermaid()
	if !strings.Contains(m, "Isolated") {
		t.Error("isolated node should be listed")
	}
	if !strings.Contains(m, "A --> B") {
		t.Error("edge should be listed")
	}
}

func TestToMermaidSorted(t *testing.T) {
	d := NewDAG()
	d.AddNode("C")
	d.AddNode("A")
	d.AddNode("B")
	d.AddEdge("C", "A")
	d.AddEdge("A", "B")

	m := d.ToMermaid()
	// Edges should be sorted: A-->B before C-->A
	aIdx := strings.Index(m, "A --> B")
	cIdx := strings.Index(m, "C --> A")
	if aIdx < 0 || cIdx < 0 {
		t.Error("edges missing")
	}
	if aIdx > cIdx {
		t.Error("edges should be sorted alphabetically")
	}
}

func TestToMermaidEmpty(t *testing.T) {
	d := NewDAG()
	m := d.ToMermaid()
	if m != "graph TD\n" {
		t.Errorf("empty DAG should produce 'graph TD\\n', got %q", m)
	}
}

func TestToMermaidSingleNode(t *testing.T) {
	d := NewDAG()
	d.AddNode("NodeName")
	m := d.ToMermaid()
	expected := "graph TD\n    NodeName\n"
	if m != expected {
		t.Errorf("single node: expected %q, got %q", expected, m)
	}
}

func TestToMermaidAsiaModel(t *testing.T) {
	// Classic Asia (Lauritzen) model: 8 nodes, 8 edges
	d := NewDAG()
	for _, n := range []string{"Asia", "Smoking", "Tuberculosis", "LungCancer", "Bronchitis", "TBorCancer", "Dyspnea", "XRay"} {
		d.AddNode(n)
	}
	d.AddEdge("Asia", "Tuberculosis")
	d.AddEdge("Smoking", "LungCancer")
	d.AddEdge("Smoking", "Bronchitis")
	d.AddEdge("Tuberculosis", "TBorCancer")
	d.AddEdge("LungCancer", "TBorCancer")
	d.AddEdge("TBorCancer", "Dyspnea")
	d.AddEdge("TBorCancer", "XRay")
	d.AddEdge("Bronchitis", "Dyspnea")

	m := d.ToMermaid()
	edgeCount := strings.Count(m, "-->")
	if edgeCount != 8 {
		t.Errorf("Asia model: expected 8 edges, got %d", edgeCount)
	}
	if !strings.HasPrefix(m, "graph TD\n") {
		t.Error("should start with graph TD")
	}
}

func TestToMermaidDeterminism(t *testing.T) {
	make := func() string {
		d := NewDAG()
		d.AddNode("A")
		d.AddNode("B")
		d.AddNode("C")
		d.AddEdge("A", "B")
		d.AddEdge("B", "C")
		return d.ToMermaid()
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("ToMermaid not deterministic")
		}
	}
}

func TestToMermaidExistingMethodsUnchanged(t *testing.T) {
	d := NewDAG()
	d.AddNode("A")
	d.AddNode("B")
	d.AddEdge("A", "B")

	// Verify existing methods still work
	gv := d.ToGraphviz()
	if !strings.Contains(gv, "digraph") {
		t.Error("ToGraphviz broken")
	}
	dag := d.ToDagitty()
	if !strings.Contains(dag, "dag") {
		t.Error("ToDagitty broken")
	}
	lav := d.ToLavaan()
	if !strings.Contains(lav, "~") {
		t.Error("ToLavaan broken")
	}
	dft := d.ToDaft()
	if !strings.Contains(dft, "daft") {
		t.Error("ToDaft broken")
	}
}

func TestMermaidNodeNameNoQuote(t *testing.T) {
	if mermaidNodeName("Simple") != "Simple" {
		t.Error("simple name should not be quoted")
	}
}

func TestMermaidNodeNameQuote(t *testing.T) {
	for _, name := range []string{"A B", "A&B", "A<B", "A>B", "A[B", "A(B", "A{B", "A;B", "A#B"} {
		result := mermaidNodeName(name)
		if !strings.HasPrefix(result, `"`) {
			t.Errorf("name %q should be quoted, got %s", name, result)
		}
	}
}
