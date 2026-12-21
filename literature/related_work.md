# Research gap and related work

Orthogonal Defect Classification motivates nonredundant defect attributes. RepairPrint
uses separate axes for observed symptoms, obligations, mechanisms, repair actions, and
scope. CWE provides a relevant vocabulary for weakness classes, but its coverage and
security focus differ from this study's general programming defects.

DeepBugs learns name-based detectors for selected JavaScript bug patterns. BugLab
trains a detector and repair model through learned synthetic bug generation.
Defects4J Dissection and ADD characterize patch evidence. Getafix and FixMiner mine
repair patterns. These projects motivate repair archives and controls for known change
information. A historical change and an independently supported mechanism require
separate provenance even when they have the same descriptive label.

DebugBench and HumanEvalFix provide multilingual injected defects. Their construction
mechanisms limit claims about authentic generated or human defects. The empirical
study of LLM-generated code defects (arXiv:2403.08937) gives a direct precedent for
taxonomy-based characterization. xLoc and Dissecting Real-World Cross-Language Bugs
study defects in multilingual software involving interlanguage interactions. This
study instead asks whether analogous obligations in separate implementations admit
comparable observations, under task-disjoint evaluation.

The working gap is a matched, label-provenance-aware measurement of how the same
explicit vocabulary changes in utility as specification, localization, repair, or
behavioral evidence becomes available. It is a proposed experimental comparison,
with antecedents in detection, patch mining, and cross-language characterization.
