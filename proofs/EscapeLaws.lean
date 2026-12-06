/-
  Scope-free schemas used to interpret verified Alloy escapes.
  α can be an atom type or a type of tuples of any fixed arity. A relation
  is its membership predicate. Equiv means extensional equality of sets.
  The unconditional theorems need no signature assumptions or cardinality
  bounds. The final theorem states the two multiplicity conditions it uses.
-/
import Init

namespace EscapeLaws

universe u
variable {α : Type u}

abbrev Rel (α : Type u) := α → Prop
def Included (a b : Rel α) := ∀ x, a x → b x
def Equiv (a b : Rel α) := ∀ x, a x ↔ b x
def Diff (a b : Rel α) : Rel α := fun x => a x ∧ ¬ b x
def Inter (a b : Rel α) : Rel α := fun x => a x ∧ b x
def Empty (a : Rel α) := ∀ x, ¬ a x
def Occupied (a : Rel α) := ∃ x, a x
def ExistsIn (s p : Rel α) := ∃ x, s x ∧ p x
def AllIn (s p : Rel α) := ∀ x, s x → p x

/-- A − C ⊆ B iff A − B ⊆ C. -/
theorem differenceExchange (a b c : Rel α) :
    Included (Diff a c) b ↔ Included (Diff a b) c := by
  constructor
  · intro h x hx
    by_cases hc : c x
    · exact hc
    · exact False.elim (hx.2 (h x ⟨hx.1, hc⟩))
  · intro h x hx
    by_cases hb : b x
    · exact hb
    · exact False.elim (hx.2 (h x ⟨hx.1, hb⟩))

theorem equalityAsInclusions (a b : Rel α) :
    Equiv a b ↔ Included a b ∧ Included b a := by
  constructor
  · intro h
    exact ⟨fun x => (h x).mp, fun x => (h x).mpr⟩
  · intro ⟨ab, ba⟩ x
    exact ⟨ab x, ba x⟩

theorem inclusionAsEmptyDifference (a b : Rel α) :
    Included a b ↔ Empty (Diff a b) := by
  constructor
  · intro h x hx
    exact hx.2 (h x hx.1)
  · intro h x ha
    by_cases hb : b x
    · exact hb
    · exact False.elim (h x ⟨ha, hb⟩)

theorem disjointAsPointwiseExclusion (a b : Rel α) :
    Empty (Inter a b) ↔ ∀ x, a x → ¬ b x := by
  constructor
  · intro h x ha hb
    exact h x ⟨ha, hb⟩
  · intro h x hx
    exact h x hx.1 hx.2

/-- A witness in S already makes S nonempty. -/
theorem existsAbsorbedByNonempty (s p : Rel α) :
    (ExistsIn s p ∨ Occupied s) ↔ Occupied s := by
  constructor
  · intro h
    rcases h with ⟨x, hs, _⟩ | hs
    · exact ⟨x, hs⟩
    · exact hs
  · exact Or.inr

/-- Rewriting the absorbed disjunct can produce many surface variants. -/
theorem changeAbsorbedDisjunct (s p q : Rel α) :
    (ExistsIn s p ∨ Occupied s) ↔ (ExistsIn s q ∨ Occupied s) :=
  (existsAbsorbedByNonempty s p).trans (existsAbsorbedByNonempty s q).symm

/-- A universal predicate on S already holds if S is empty. -/
theorem nonemptyGuardOnUniversal (s p : Rel α) :
    (Occupied s → AllIn s p) ↔ AllIn s p := by
  constructor
  · intro h x hs
    exact h ⟨x, hs⟩ x hs
  · intro h _
    exact h

theorem implicationAsDisjunction (p q : Prop) : (p → q) ↔ (¬p ∨ q) := by
  constructor
  · intro h
    by_cases hp : p
    · exact Or.inr (h hp)
    · exact Or.inl hp
  · intro h hp
    exact h.elim (fun hn => False.elim (hn hp)) id

theorem universalAsNoCounterexample (s p : Rel α) :
    AllIn s p ↔ ¬ ExistsIn s (fun x => ¬ p x) := by
  constructor
  · intro h ⟨x, hs, hn⟩
    exact hn (h x hs)
  · intro h x hs
    by_cases hp : p x
    · exact hp
    · exact False.elim (h ⟨x, hs, hp⟩)

def AtMostOne (s : Rel α) := ∀ x y, s x → s y → x = y

/-- A nonempty subset of a set containing at most one tuple is the whole set. -/
theorem equalityFromLoneAndSome (a b : Rel α) (ha : AtMostOne a) (hb : Occupied b) :
    Equiv a b ↔ Included b a := by
  constructor
  · intro h x hbx
    exact (h x).mpr hbx
  · intro ba x
    constructor
    · intro hax
      obtain ⟨y, hby⟩ := hb
      have hxy := ha x y hax (ba y hby)
      rw [hxy]
      exact hby
    · exact ba x

end EscapeLaws
