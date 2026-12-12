/-
  Selected laws from the v3.7 residual search. A carrier can be the type of
  tuples of any fixed arity. The two arguments of a relation may themselves
  be tuple blocks, with no finiteness or nonemptiness assumption. "one" is
  unique membership, independent of the bitwidth of Alloy integers.

  The proofs are about the stated predicates. The Alloy surfaces, their
  variable bindings, declaration guards and countermodels are recorded in
  evidence/v3.7/escape-laws-lean. There is no verified Alloy front end here.
-/
import Init

namespace EscapeLawsV37

universe u v
variable {α : Type u} {β : Type v}

abbrev Rel (α : Type u) := α → Prop
def Included (a b : Rel α) := ∀ x, a x → b x
def Equiv (a b : Rel α) := ∀ x, a x ↔ b x
def Diff (a b : Rel α) : Rel α := fun x => a x ∧ ¬ b x
def Union (a b : Rel α) : Rel α := fun x => a x ∨ b x
def Inter (a b : Rel α) : Rel α := fun x => a x ∧ b x
def Empty (a : Rel α) := ∀ x, ¬ a x
def One (a : Rel α) := ∃ x, a x ∧ ∀ y, a y → y = x
def Single (x : α) : Rel α := fun y => y = x
def Image (a : Rel α) (r : α → β → Prop) : Rel β :=
  fun y => ∃ x, a x ∧ r x y

/-- A − C ⊆ B iff B ∪ C = A, when both parts stay in A. -/
theorem carrierCover (a b c : Rel α) (hb : Included b a) (hc : Included c a) :
    Included (Diff a c) b ↔ Equiv (Union b c) a := by
  constructor
  · intro h x
    constructor
    · exact fun t => Or.elim t (hb x) (hc x)
    · intro ha
      by_cases t : c x
      · exact Or.inr t
      · exact Or.inl (h x ⟨ha, t⟩)
  · intro h x hx
    exact ((h x).mpr hx.1).resolve_right hx.2

/-- The carrier-restricted variant found on a different human input. -/
theorem carrierCoverInter (a b c : Rel α) (hb : Included b a) (hc : Included c a) :
    Included (Diff a (Inter a c)) b ↔ Equiv (Union b c) a := by
  refine Iff.trans ?_ (carrierCover a b c hb hc)
  constructor
  · exact fun h x t => h x ⟨t.1, fun s => t.2 s.2⟩
  · exact fun h x t => h x ⟨t.1, fun s => t.2 ⟨t.1, s⟩⟩

/-- These four transformations need neither carrier condition. -/
theorem subtractOnRight (a b c : Rel α) :
    Included (Diff a c) b ↔ Included (Diff a c) (Diff b c) := by
  exact ⟨fun h x t => ⟨h x t, t.2⟩, fun h x t => (h x t).1⟩

theorem addOnRight (a b c : Rel α) :
    Included (Diff a c) b ↔ Included (Diff a c) (Union b c) := by
  exact ⟨fun h x t => Or.inl (h x t), fun h x t => (h x t).resolve_right t.2⟩

theorem subtractUnion (a b c : Rel α) :
    Included (Diff a c) b ↔ Included (Diff a (Union b c)) b := by
  constructor
  · exact fun h x t => h x ⟨t.1, fun hc => t.2 (Or.inr hc)⟩
  · intro h x t
    by_cases hb : b x
    · exact hb
    · exact h x ⟨t.1, fun s => s.elim hb t.2⟩

theorem subtractTwice (a b c : Rel α) :
    Included (Diff a c) b ↔ Included (Diff (Diff a b) c) b := by
  constructor
  · exact fun h x t => h x ⟨t.1.1, t.2⟩
  · intro h x t
    by_cases hb : b x
    · exact hb
    · exact h x ⟨⟨t.1, hb⟩, t.2⟩

/-- Arbitrary relation r. In particular r may be the closure ^F0.
    The observed instance further identifies the target t with b. -/
theorem liftRows (a b : Rel α) (t : Rel β) (r : α → β → Prop)
    (hb : Included b a) :
    (∀ x, a x → b x → Included (r x) t) ↔
    (∀ x, a x → b x → Included (Image b r) t) := by
  constructor
  · intro h _ _ _ y hy
    obtain ⟨z, bz, rz⟩ := hy
    exact h z (hb z bz) bz y rz
  · exact fun h x ax bx y xy => h x ax bx y ⟨x, bx, xy⟩

/-- Empty image iff empty relation, under a first-column bound. -/
theorem emptyImage (a : Rel α) (r : α → β → Prop)
    (domain : ∀ x y, r x y → a x) :
    Empty (Image a r) ↔ ∀ x y, ¬ r x y := by
  constructor
  · exact fun h x y xy => h y ⟨x, domain x y xy, xy⟩
  · intro h y t
    obtain ⟨x, _, xy⟩ := t
    exact h x y xy

/-- Disjointness of the joined image distributes over rows. -/
theorem disjointImage (a : Rel α) (b : Rel β) (r : α → β → Prop) :
    Empty (Inter (Image a r) b) ↔ ∀ x, a x → Empty (Inter (r x) b) := by
  constructor
  · exact fun h x ax y t => h y ⟨⟨x, ax, t.1⟩, t.2⟩
  · intro h y t
    obtain ⟨⟨x, ax, xy⟩, by'⟩ := t
    exact h x ax y ⟨xy, by'⟩

/-- Two independent binders replace a joined domain. -/
theorem imageAsExcludedPairs (a : Rel α) (b : Rel β) (r : α → β → Prop) :
    (∀ y, Image a r y → ¬ b y) ↔ (∀ x, a x → ∀ y, b y → ¬ r x y) := by
  constructor
  · exact fun h x ax y by' xy => h y ⟨x, ax, xy⟩ by'
  · intro h y t by'
    obtain ⟨x, ax, xy⟩ := t
    exact h x ax y by' xy

theorem imageAsNoWitness (a : Rel α) (b : Rel β) (r : α → β → Prop) :
    (∀ y, Image a r y → ¬ b y) ↔ (∀ x, a x → ¬ ∃ y, b y ∧ r x y) := by
  refine Iff.trans (imageAsExcludedPairs a b r) ?_
  constructor
  · intro h x ax t
    obtain ⟨y, by', xy⟩ := t
    exact h x ax y by' xy
  · exact fun h x ax y by' xy => h x ax ⟨y, by', xy⟩

/-- The bound is needed only on reachable forbidden targets. Either a target
    subtype or a field range bound suffices in the archived declaration. -/
theorem forbiddenRow (a : Rel α) (b c : Rel β) (r : α → β → Prop)
    (guard : ∀ x y, a x → r x y → b y → c y) :
    (∀ x, a x → ∀ y, c y → r x y → ¬ b y) ↔
    (∀ x, a x → ∀ y, c y → r x y → ∀ z, b z → ¬ r x z) := by
  constructor
  · exact fun h x ax _ _ _ z bz xz => h x ax z (guard x z ax xz bz) xz bz
  · exact fun h x ax y cy xy by' => h x ax y cy xy y by' xy

/-- A singleton tuple minus an arbitrary relation has exactly one element
    precisely when the tuple is absent. No integer cardinality operator. -/
theorem missingTuple (x : α) (r : Rel α) :
    (¬ r x) ↔ One (Diff (Single x) r) := by
  constructor
  · exact fun hn => ⟨x, ⟨rfl, hn⟩, fun _ t => t.1⟩
  · intro t
    obtain ⟨y, ⟨eq, hn⟩, _⟩ := t
    exact (show y = x from eq) ▸ hn

theorem missingProduct (a : Rel α) (b : Rel β) (r : Rel (α × β)) :
    (∀ x, a x → ∀ y, b y → ¬ r (x, y)) ↔
    (∀ x, a x → ∀ y, b y → One (Diff (Single (x, y)) r)) := by
  constructor
  · exact fun h x ax y by' => (missingTuple (x, y) r).mp (h x ax y by')
  · exact fun h x ax y by' => (missingTuple (x, y) r).mpr (h x ax y by')

end EscapeLawsV37
