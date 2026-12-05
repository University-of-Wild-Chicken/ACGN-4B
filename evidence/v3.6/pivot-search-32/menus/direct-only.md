# Direct-RLVR-only rewrites in the eight-draw comparison

Each entry gives the original predicate, the model rewrite and membership in its full eligible one-step mutation menu. Inside entries include the exact menu spelling with the same normalized key. Draw numbers refer to the eight direct model attempts for that input. The machine-readable membership file also includes the discoveries shared with the eight-draw uniform arm.

## a96192b7ef67c53b8ea294ae · draw 4 · outside

Group `trash_fol/inv5` · synthetic

**Declarations**

`sig S9 { F20 : set S9 } sig S2 in S9 { } sig S109 in S9 { }`

**Input**

`((some S9) implies ((S9 - S109) in S2))`

**Rewrite**

`((some S9) implies ((S9 - S2) in S109))`

## a96192b7ef67c53b8ea294ae · draw 6 · outside

Group `trash_fol/inv5` · synthetic

**Declarations**

`sig S9 { F20 : set S9 } sig S2 in S9 { } sig S109 in S9 { }`

**Input**

`((some S9) implies ((S9 - S109) in S2))`

**Rewrite**

`((S9 - S109) in S2)`

## f5e0145cd03d90293e0b3fc7 · draw 1 · outside

Group `trash_rl/inv7` · synthetic

**Declarations**

`sig S89 { F11 : set S89 } sig S104 in S89 { } sig S105 in S89 { }`

**Input**

`((some S89) implies ((no ((S89 . F11) & S104)) and (all V163 : (S89 . F11) | (V163 !in S104))))`

**Rewrite**

`(no ((S89 . F11) & S104)) and (all V163 : (S89 . F11) | (V163 !in S104))`

## f5e0145cd03d90293e0b3fc7 · draw 4 · outside

Group `trash_rl/inv7` · synthetic

**Declarations**

`sig S89 { F11 : set S89 } sig S104 in S89 { } sig S105 in S89 { }`

**Input**

`((some S89) implies ((no ((S89 . F11) & S104)) and (all V163 : (S89 . F11) | (V163 !in S104))))`

**Rewrite**

`((all S89 : S89 | (no ((S89 . F11) & S104))))`

## 17eed8f53db2743c40dcbe56 · draw 1 · outside

Group `trash_fol/inv7` · synthetic

**Declarations**

`sig S7 { F75 : set S7 } sig S52 in S7 { } sig S46 in S7 { }`

**Input**

`((some S7) implies (all V190 : S7 | (no ((V190 . F75) & S52))))`

**Rewrite**

`(all V190 : S7 | (no ((V190 . F75) & S52)))`

## 97e1924fb0500d523721ba1a · draw 1 · outside

Group `trash_fol/inv5` · synthetic

**Declarations**

`sig S29 { F42 : set S29 } sig S58 in S29 { } sig S70 in S29 { }`

**Input**

`((all V164 : S29 | ((V164 in S70) or (V164 in S58))) and (some S29))`

**Rewrite**

`((all V164 : S29 | ((V164 in S70) or (V164 in S58))) and ((some S58) or (some S70)))`

## fbac3dc67632e8dfd15ec735 · draw 5 · outside

Group `trash_rl/inv1` · alloy4fun

**Declarations**

`sig S0 { F0 : set S0 } sig S1 in S0 { } sig S2 in S0 { }`

**Input**

`(all V0 : S1 | (V0 in none))`

**Rewrite**

`(all V0 : S1 | (S1 = none))`

## 974ed55bbdcabaa855f9134b · draw 6 · outside

Group `trash_rl/inv4` · synthetic

**Declarations**

`sig S52 { F88 : set S52 } sig S74 in S52 { } sig S85 in S52 { }`

**Input**

`((some S85) implies (all V185 : S85 | (V185 !in S74)))`

**Rewrite**

`all V185 : S85 | (V185 !in S74)`

## f2b33f86bd46dad296ba6260 · draw 5 · outside

Group `trash_fol/inv5` · synthetic

**Declarations**

`sig S4 { F85 : set S4 } sig S15 in S4 { } sig S11 in S4 { }
one sig V183 in S4 {}`

**Input**

`(((V183 !in S15) => (V183 in S11)) iff (some S4))`

**Rewrite**

`(V183 !in S15) => (V183 in S11)`

## 902da91b800e3038c8f76bad · draw 6 · outside

Group `trash_fol/inv7` · synthetic

**Declarations**

`sig S63 { F52 : set S63 } sig S51 in S63 { } sig S29 in S63 { }
one sig V255 in S63 {}`

**Input**

`((no ((V255 . F52) & S51)) iff (some F52))`

**Rewrite**

`((no (S51) & (V255.F52)) iff (some F52.S63))`

## 26f44256dc4101ba6c49819a · draw 1 · outside

Group `trash_fol/inv5` · alloy4fun

**Declarations**

`sig S0 { F0 : set S0 } sig S1 in S0 { } sig S2 in S0 { }`

**Input**

`(all V0 : (S0 - S2) | (V0 in S1))`

**Rewrite**

`(all V0 : (S0 - S1) | (V0 in S2))`

## 26f44256dc4101ba6c49819a · draw 8 · outside

Group `trash_fol/inv5` · alloy4fun

**Declarations**

`sig S0 { F0 : set S0 } sig S1 in S0 { } sig S2 in S0 { }`

**Input**

`(all V0 : (S0 - S2) | (V0 in S1))`

**Rewrite**

`(all V1 : S0 | not (V1 in S1) implies V1 in S2)`

## 2a528a4ba5bc6e265dfe21f7 · draw 2 · inside

Group `trash_rl/inv2` · alloy4fun

**Declarations**

`sig S0 { F0 : set S0 } sig S1 in S0 { } sig S2 in S0 { }`

**Input**

`((all V0 : S0 | (V0 in S1)) and (S0 in S1))`

**Rewrite**

`all V0 : S0 | (V0 in S1) and (S1 in S0)`

**Menu witness**

`( ( all V0 : S0 | ( V0 in S1 ) ) and ( ( S1 ) in ( S0 ) ) )`

## 2a528a4ba5bc6e265dfe21f7 · draw 4 · outside

Group `trash_rl/inv2` · alloy4fun

**Declarations**

`sig S0 { F0 : set S0 } sig S1 in S0 { } sig S2 in S0 { }`

**Input**

`((all V0 : S0 | (V0 in S1)) and (S0 in S1))`

**Rewrite**

`all V0 : S0 | (V0 in S1) and (S0 in S1)`

## ada8db2c79a9f0e32693e25f · draw 2 · outside

Group `lts/inv5` · synthetic

**Declarations**

`sig S31 { F90 : S96 -> S31 } sig S122 in S31 { } sig S96 { }`

**Input**

`((some S96) implies (all disj V155, V4 : S31 | (((V155 . F90) . S31) = ((V4 . F90) . S31))))`

**Rewrite**

`(all disj V155, V4 : S31 | (((V155 . F90) . S31) = ((V4 . F90) . S31)))`

## 52ce98424839bde0e73f1074 · draw 1 · inside

Group `trash_rl/inv4` · alloy4fun

**Declarations**

`sig S0 { F0 : set S0 } sig S1 in S0 { } sig S2 in S0 { }
one sig V0 in S2 {}`

**Input**

`((V0 in S2) => (! (V0 in S1)))`

**Rewrite**

`(! (V0 in S1))`

**Menu witness**

`( ( ( V0 in S2 ) ) and ( ( ! ( V0 in S1 ) ) ) )`

## 32ec40d1c5391f919cf9775f · draw 7 · outside

Group `trash_fol/inv10` · synthetic

**Declarations**

`sig S60 { F124 : set S60 } sig S122 in S60 { } sig S47 in S60 { }`

**Input**

`((some S60) implies (all V54, V205 : S60 | ((((V54 -> V205) in F124) and (V54 in S122)) => (V205 in S122))))`

**Rewrite**

`((all V54, V205 : S60 | ((((V54 -> V205) in F124) and (V54 in S122)) => (V205 in S122))))`

## 0ff01710d547c6844e5dd1a2 · draw 7 · outside

Group `trash_rl/inv10` · synthetic

**Declarations**

`sig S40 { F124 : set S40 } sig S127 in S40 { } sig S17 in S40 { }`

**Input**

`((some S127) implies (all V81 : S127 | ((V81 . (^ F124)) in S127)))`

**Rewrite**

`((some S40) implies ((all V81 : S127 | ((V81 . (^ F124)) in S127))))`

## e15f2141c6b618f9bed8ebbe · draw 2 · outside

Group `trash_fol/inv1` · synthetic

**Declarations**

`sig S29 { F73 : set S29 } sig S73 in S29 { } sig S64 in S29 { }`

**Input**

`((some S64) implies (S73 = none))`

**Rewrite**

`((some S73) implies (S64 = none))`

## acef546856be5d996fffc190 · draw 6 · outside

Group `trash_fol/inv4` · synthetic

**Declarations**

`sig S109 { F49 : set S109 } sig S2 in S109 { } sig S19 in S109 { }
one sig V134 in S19 {}`

**Input**

`((V134 !in S2) iff (some S109))`

**Rewrite**

`((V134 !in S2) iff (some S19))`

## acef546856be5d996fffc190 · draw 8 · outside

Group `trash_fol/inv4` · synthetic

**Declarations**

`sig S109 { F49 : set S109 } sig S2 in S109 { } sig S19 in S109 { }
one sig V134 in S19 {}`

**Input**

`((V134 !in S2) iff (some S109))`

**Rewrite**

`((some S19) iff (V134 !in S2))`

## c3d624a79959b0260af56cef · draw 7 · outside

Group `lts/inv5` · synthetic

**Declarations**

`sig S73 { F58 : S53 -> S73 } sig S19 in S73 { } sig S53 { }
one sig V25 in S73 {}`

**Input**

`((((V25 . F58) . S73) = ((S73 . F58) . S73)) iff (some S73))`

**Rewrite**

`(((V25 . F58) . S73) = ((S73 . F58) . S73)) iff (some V25)`

## e668f837f617a615ffb316d1 · draw 2 · outside

Group `trash_rl/inv10` · alloy4fun

**Declarations**

`sig S0 { F0 : set S0 } sig S1 in S0 { } sig S2 in S0 { }`

**Input**

`(all V0 : S0 | ((V0 in S1) => ((V0 . (^ F0)) in S1)))`

**Rewrite**

`(all V0 : S0 | ((V0 in S1) => ((V0 . F0) in S1)))`

## 32a9203b30e56754a7ded686 · draw 1 · outside

Group `lts/inv1` · synthetic

**Declarations**

`sig S52 { F94 : S118 -> S52 } sig S74 in S52 { } sig S118 { }`

**Input**

`((some S52) implies (all V117 : S52 | (some (V117 . F94))))`

**Rewrite**

`(all V117 : S52 | (some (V117 . F94)))`

## 2d5e5bb07bbacd295c34ad5c · draw 5 · outside

Group `trash_fol/inv7` · synthetic

**Declarations**

`sig S111 { F63 : set S111 } sig S86 in S111 { } sig S97 in S111 { }
one sig V240 in S111 {}
one sig V32 in S111 {}`

**Input**

`(((V32 -> V240) in F63) or (some F63))`

**Rewrite**

`(((V240 -> V32) in F63) or (some F63))`

## e5c4ee0af43770b75b05b2c6 · draw 3 · outside

Group `trash_rl/inv7` · synthetic

**Declarations**

`sig S51 { F70 : set S51 } sig S68 in S51 { } sig S64 in S51 { }`

**Input**

`((some F70) implies (all V112 : S51 | ((V112 in S68) => (no (F70 . V112)))))`

**Rewrite**

`(all V112 : S51 | ((V112 in S68) => (no (F70 . V112))))`

## a6d8706b747847d3397ba010 · draw 4 · outside

Group `trash_fol/inv4` · synthetic

**Declarations**

`sig S31 { F126 : set S31 } sig S60 in S31 { } sig S58 in S31 { }`

**Input**

`((some S60) implies (all V146 : S31 | ((V146 in S60) => (V146 !in S58))))`

**Rewrite**

`((some S58) implies (all V146 : S31 | ((V146 in S58) => (V146 !in S60))))`

## a6d8706b747847d3397ba010 · draw 7 · outside

Group `trash_fol/inv4` · synthetic

**Declarations**

`sig S31 { F126 : set S31 } sig S60 in S31 { } sig S58 in S31 { }`

**Input**

`((some S60) implies (all V146 : S31 | ((V146 in S60) => (V146 !in S58))))`

**Rewrite**

`(all V146 : S31 | ((V146 in S60) implies (V146 !in S58)))`

## 82fe6d18f3afc80c15f7b121 · draw 5 · outside

Group `trash_fol/inv2` · synthetic

**Declarations**

`sig S15 { F95 : set S15 } sig S44 in S15 { } sig S22 in S15 { }`

**Input**

`((some S15) implies (no (S15 - S44)))`

**Rewrite**

`no (S15 - S44)`

## f0dd85ef2ff3283f94fe72a3 · draw 2 · outside

Group `trash_rl/inv4` · synthetic

**Declarations**

`sig S4 { F32 : set S4 } sig S69 in S4 { } sig S36 in S4 { }
one sig V63 in S69 {}`

**Input**

`((some S69) implies (V63 in S36))`

**Rewrite**

`((some S4) implies (V63 in S36))`

## 7caf9c7b8088b1d2b635fa5e · draw 2 · outside

Group `trash_fol/inv4` · synthetic

**Declarations**

`sig S14 { F33 : set S14 } sig S59 in S14 { } sig S78 in S14 { }
one sig V80 in S14 {}`

**Input**

`(((V80 in S78) => (! (V80 in S59))) and (some S14))`

**Rewrite**

`((V80 in S78) => (all S59 : S59 | not (V80 in S59))) and (some S14)`

## ec7de30452b005e73020c496 · draw 6 · outside

Group `trash_rl/inv1` · alloy4fun

**Declarations**

`sig S0 { F0 : set S0 } sig S1 in S0 { } sig S2 in S0 { }`

**Input**

`(all V0 : S0 | (V0 !in S1))`

**Rewrite**

`(all V0 : S0 | (all V1 : S1 | V0 !in V1))`

## 1e67d8c2a1773630778a2804 · draw 2 · outside

Group `trash_rl/inv3` · synthetic

**Declarations**

`sig S119 { F4 : set S119 } sig S21 in S119 { } sig S53 in S119 { }`

**Input**

`((some V22 : S119 | (V22 in S21)) or (some S119))`

**Rewrite**

`((some V22 : S119 | (V22 in S53)) or (some S119))`

## 5f531f8c83d2710254a385b7 · draw 4 · outside

Group `trash_fol/inv10` · synthetic

**Declarations**

`sig S27 { F114 : set S27 } sig S25 in S27 { } sig S46 in S27 { }
one sig V21 in S27 {}`

**Input**

`((some S27) implies ((V21 in S25) => ((V21 . F114) in S25)))`

**Rewrite**

`((some S25) implies ((V21 in S25) => ((V21 . F114) in S25)))`

## cc451b166c809a21ed5ee877 · draw 7 · outside

Group `trash_rl/inv6` · synthetic

**Declarations**

`sig S65 { F58 : set S65 } sig S124 in S65 { } sig S114 in S65 { }`

**Input**

`((some S65) implies (all V254, V72, V120 : S65 | ((((V254 -> V120) in F58) and ((V254 -> V72) in F58)) => (V72 = V120))))`

**Rewrite**

`((all V254, V72, V120 : S65 | ((((V254 -> V120) in F58) and ((V254 -> V72) in F58)) => (V72 = V120))))`

## cc7034c5c08806758b731e00 · draw 8 · outside

Group `trash_rl/inv6` · synthetic

**Declarations**

`sig S76 { F113 : set S76 } sig S96 in S76 { } sig S9 in S76 { }
one sig V37 in S76 {}
one sig V28 in S76 {}
one sig V140 in S76 {}`

**Input**

`((some F113) implies ((((V37 -> V140) in F113) and ((V37 -> V28) in F113)) => (V28 = V140)))`

**Rewrite**

`((not ((V37 -> V140) in F113) or not ((V37 -> V28) in F113)) or V28 = V140)`

## 050467aebddcefe08eed87c8 · draw 5 · outside

Group `trash_fol/inv8` · synthetic

**Declarations**

`sig S78 { F10 : set S78 } sig S73 in S78 { } sig S14 in S78 { }`

**Input**

`((some F10) implies (all V24 : S78 | (all V26 : S78 | ((V24 -> V26) !in F10))))`

**Rewrite**

`(all V24 : S78 | (all V26 : S78 | (V24 -> V26) !in F10))`

## 75c6e8ea2f5da0b221d56eb8 · draw 2 · outside

Group `trash_fol/inv8` · synthetic

**Declarations**

`sig S18 { F113 : set S18 } sig S112 in S18 { } sig S26 in S18 { }`

**Input**

`((no V192, V144 : S18 | ((V192 -> V144) in F113)) iff (some S26))`

**Rewrite**

`((some V192, V144 : S18 | ((V192 -> V144) in F113)) iff (no S26))`

## e2bc979ccc11b697aeb627af · draw 2 · outside

Group `trash_fol/inv5` · alloy4fun

**Declarations**

`sig S0 { F0 : set S0 } sig S1 in S0 { } sig S2 in S0 { }`

**Input**

`((S0 - (S0 & S2)) in S1)`

**Rewrite**

`((S0 - S1) in S2)`

## 387e2c1bdde47a2cf2d7a409 · draw 5 · outside

Group `trash_fol/inv6` · synthetic

**Declarations**

`sig S13 { F48 : set S13 } sig S45 in S13 { } sig S38 in S13 { }`

**Input**

`((some S13) implies (all V25 : S13, V19, V157 : S13 | ((((V25 -> V19) in F48) and ((V25 -> V157) in F48)) => (V19 = V157))))`

**Rewrite**

`((all V25 : S13, V19, V157 : S13 | ((((V25 -> V19) in F48) and ((V25 -> V157) in F48)) => (V19 = V157))))`

## 1f6f2f2271a018316006f46e · draw 5 · outside

Group `trash_fol/inv4` · synthetic

**Declarations**

`sig S15 { F34 : set S15 } sig S123 in S15 { } sig S17 in S15 { }`

**Input**

`((some S15) implies (no (S17 & S123)))`

**Rewrite**

`((some S123) implies (no (S17 & S123)))`

## 1f6f2f2271a018316006f46e · draw 7 · outside

Group `trash_fol/inv4` · synthetic

**Declarations**

`sig S15 { F34 : set S15 } sig S123 in S15 { } sig S17 in S15 { }`

**Input**

`((some S15) implies (no (S17 & S123)))`

**Rewrite**

`(no (S17 & S123))`

## 160e914ed164182de50d8252 · draw 1 · outside

Group `trash_fol/inv7` · synthetic

**Declarations**

`sig S15 { F13 : set S15 } sig S66 in S15 { } sig S60 in S15 { }`

**Input**

`((some S15) implies (all V220 : S15, V47 : S15 | (((V220 -> V47) in F13) => (V47 !in S66))))`

**Rewrite**

`(all V220 : S15, V47 : S15 | (((V220 -> V47) in F13) => (V47 !in S66)))`

## d06354b7723b57370ee33dd6 · draw 1 · outside

Group `trash_rl/inv4` · synthetic

**Declarations**

`sig S36 { F120 : set S36 } sig S35 in S36 { } sig S53 in S36 { }
one sig V122 in S53 {}`

**Input**

`(((V122 in S53) => (! (V122 in S35))) and (some S53))`

**Rewrite**

`((V122 in S35) => (! (V122 in S36)))`

## d06354b7723b57370ee33dd6 · draw 8 · outside

Group `trash_rl/inv4` · synthetic

**Declarations**

`sig S36 { F120 : set S36 } sig S35 in S36 { } sig S53 in S36 { }
one sig V122 in S53 {}`

**Input**

`(((V122 in S53) => (! (V122 in S35))) and (some S53))`

**Rewrite**

`((V122 in S53) => (V122 not in S35))`

## 00e4769699a3aa5bf38c0703 · draw 4 · inside

Group `trash_rl/inv8` · synthetic

**Declarations**

`sig S71 { F21 : set S71 } sig S115 in S71 { } sig S29 in S71 { }
one sig V69 in S71 {}`

**Input**

`((some S71) implies (no ((V69 . F21) & S71)))`

**Rewrite**

`(no ((V69 . F21) & S71))`

**Menu witness**

`( ( ( some S71 ) ) and ( ( no ( ( V69 . F21 ) & S71 ) ) ) )`

## ac325940ef686a25c07875b3 · draw 8 · outside

Group `trash_fol/inv6` · synthetic

**Declarations**

`sig S120 { F57 : set S120 } sig S12 in S120 { } sig S23 in S120 { }`

**Input**

`((all V147, V208, V220 : S120 | ((((V147 -> V208) in F57) and ((V147 -> V220) in F57)) => (V208 = V220))) iff (some S120))`

**Rewrite**

`((all V147, V208, V220 : S120 | ((((V147 -> V208) in F57) and ((V147 -> V220) in F57)) => (V208 = V220))) and some S120)`

## 8a2196c4709807e4639f2f12 · draw 1 · outside

Group `trash_fol/inv2` · synthetic

**Declarations**

`sig S6 { F47 : set S6 } sig S27 in S6 { } sig S108 in S6 { }`

**Input**

`((some S6) implies (no V31 : S6 | (V31 !in S27)))`

**Rewrite**

`(no V31 : S6 | (V31 !in S27))`

## 58a2ced27d5f902844bfaf8c · draw 1 · outside

Group `trash_fol/inv5` · synthetic

**Declarations**

`sig S8 { F98 : set S8 } sig S90 in S8 { } sig S31 in S8 { }`

**Input**

`((all V47 : (S8 - S31) | (V47 in S90)) or (some S31))`

**Rewrite**

`((all V47 : S8 - S90 | (V47 in S31)) or (some S31))`

## 58a2ced27d5f902844bfaf8c · draw 7 · outside

Group `trash_fol/inv5` · synthetic

**Declarations**

`sig S8 { F98 : set S8 } sig S90 in S8 { } sig S31 in S8 { }`

**Input**

`((all V47 : (S8 - S31) | (V47 in S90)) or (some S31))`

**Rewrite**

`(all V47 : S8 | not (V47 in S31) implies (V47 in S90)) or (some S31)`

## 58a2ced27d5f902844bfaf8c · draw 8 · outside

Group `trash_fol/inv5` · synthetic

**Declarations**

`sig S8 { F98 : set S8 } sig S90 in S8 { } sig S31 in S8 { }`

**Input**

`((all V47 : (S8 - S31) | (V47 in S90)) or (some S31))`

**Rewrite**

`((all V47 : S8 | (V47 in S8) and (V47 not in S31) and (V47 in S90)) or (some S31))`

## 387778620014961227c26245 · draw 7 · outside

Group `trash_fol/inv4` · synthetic

**Declarations**

`sig S80 { F76 : set S80 } sig S93 in S80 { } sig S92 in S80 { }
one sig V212 in S80 {}`

**Input**

`(((V212 in S93) => (V212 !in S92)) iff (some S80))`

**Rewrite**

`((V212 in S93) <=> (some S80)) => (V212 !in S92)`

## a2390036b45dfb7a610c2f05 · draw 4 · outside

Group `lts/inv1` · synthetic

**Declarations**

`sig S4 { F36 : S12 -> S4 } sig S25 in S4 { } sig S12 { }`

**Input**

`((no V47 : S4 | (no (V47 . F36))) iff (some S4))`

**Rewrite**

`((some V47 : S4 | (no (V47 . F36))) iff (no S4))`

## 604c0d016e9c12a86de80bf7 · draw 8 · outside

Group `trash_fol/inv2` · synthetic

**Declarations**

`sig S67 { F123 : set S67 } sig S64 in S67 { } sig S79 in S67 { }`

**Input**

`((S64 = S67) and (some F123))`

**Rewrite**

`((S64 = S67) and (some S64.F123))`

## cf44884a7b409981a74b52d9 · draw 2 · outside

Group `lts/inv5` · synthetic

**Declarations**

`sig S68 { F95 : S2 -> S68 } sig S30 in S68 { } sig S2 { }`

**Input**

`((some S2) implies (all V181 : S68 | (((V181 . F95) . S68) = ((S68 . F95) . S68))))`

**Rewrite**

`(all V181 : S68 | (((V181 . F95) . S68) = ((S68 . F95) . S68)))`

## 951f29c845ab1ec1cb71c8f9 · draw 4 · outside

Group `trash_rl/inv7` · synthetic

**Declarations**

`sig S45 { F30 : set S45 } sig S115 in S45 { } sig S126 in S45 { }`

**Input**

`((some S45) implies (no ((S45 . F30) & S115)))`

**Rewrite**

`(no ((S45 . F30) & S115))`

## 90138553ba28c4293a9b8e62 · draw 6 · outside

Group `lts/inv5` · synthetic

**Declarations**

`sig S92 { F90 : S47 -> S92 } sig S124 in S92 { } sig S47 { }
one sig V91 in S92 {}
one sig V241 in S92 {}
one sig V99 in S47 {}`

**Input**

`(((some (V99 . (V91 . F90))) => (some (V99 . (V241 . F90)))) iff (some S47))`

**Rewrite**

`((some (V99 . (V91 . F90))) => (some (V99 . (V241 . F90)))) iff (some S92)`

## a962e474ddf97775f3554d67 · draw 2 · outside

Group `trash_fol/inv7` · synthetic

**Declarations**

`sig S113 { F63 : set S113 } sig S114 in S113 { } sig S77 in S113 { }
one sig V139 in S113 {}`

**Input**

`((some S113) implies (all V18 : S113 | (((V139 -> V18) in F63) => (V18 !in S114))))`

**Rewrite**

`((some S113) iff (all V18 : S113 | (((V139 -> V18) in F63) => (V18 !in S114))))`
