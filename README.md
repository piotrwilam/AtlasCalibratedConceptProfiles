# AtlasCalibratedConceptProfiles — v2

The **calibrated concept profile**: a way of reading a language model's MLP neurons that is a
measurement rather than a number. It states the population of prompts it reads over, gives
every value a unit and an uncertainty, carries a licence of eight checks, and declares the
resolution below which it cannot separate two checkpoints.

## The papers

This repository is the code of **"Calibrated concept profiles: making the reading of a model's
neurons a measurement"** (Wilam, 2026; arXiv 2611.09196). Tag `v1` is the code of the paper's
first version; this version, `v2`, is the code of the present one. Appendix D.1 of the paper says
what changed between them.

A second paper reads the same dataset with this instrument — **"Representational Drift in a
Code Model: Behaviour Settles, Which Neurons Carry It Does Not"** (Wilam, 2026). Its own scripts
are in `AtlasRepresentationalDrift`, which depends on this repository and not the other way round.

## The dataset this reads

Every script reads the dataset **`piotrwilam/AtlasOpenCoder`**, through `$ATLAS_DATA`:

```sh
hf download piotrwilam/AtlasOpenCoder --repo-type dataset --revision v2 --local-dir ./AtlasOpenCoder
export ATLAS_DATA=./AtlasOpenCoder
```

Tag `v2` of the dataset holds every file of `v1` unchanged, and adds the files of the present
paper (see *Release* below). Both use the same yardstick of 20 cells. The dataset's
`MANIFEST_PAPER1_v4.md`, like Table D.1 of the paper, gives the file and the script behind every
figure and table. In this repository and in the dataset, "version 4", `v4` and `paper1_v4` name the
present version of the paper by its working number; "`v1`" names both the first version of the
paper and the first tag of the code and the dataset.

## Before reading a profile

From Appendix E.1 of the paper, where each point is stated with its evidence.

1. **What a profile is.** For one construct, the response of each neuron to the construct as set
   A writes it, against the same token in another role as set B writes it. It is not the
   response to the construct alone.
2. **What can be relied on.** The values come from the model and not from the arithmetic
   (checks 7a and 7b). Each value has a standard error, about twice as large as needed
   (check 5). A second build names 85% of the same neurons. A change between two checkpoints is
   beyond the noise if it is larger than one twin unit; neighbouring checkpoints differ by two to
   four.
3. **A neuron at one checkpoint.** Sets A and B differ in their companions for every construct
   (check 6). A neuron may be in a carrier set because of what is written around the construct,
   such as the call around a built-in name. A statement that a neuron responds to a construct
   should carry this qualification.
4. **A list of neurons.** About one neuron in seven of a carrier set is not named by a second
   build. The membership of a single neuron is likely, not certain.
5. **One construct across training** is less affected: the prompts are the same at every
   checkpoint, so a change of the profile is a change in the model, though it can still be a
   change in the response to the companions. For `For` and `With`, re-weighting set B to set A's
   companions moves the overlap of carrier sets between references by at most 0.009.
6. **What is outside:** another model, another training run, the 19 constructs that fail the
   read-site gate, and any concept that is not in the list of constructs.

## Where the profiles are

For a construct `<c>` at a reference `<ref>` (a checkpoint branch such as
`pretrain_iter_0484865`, or `untrained`):

| what | where in the dataset |
|---|---|
| the carrier sets (5% of the neurons, 7,373 of 147,456), both twins | `validation/paper1_v4/carriers_v4/<ref>.npz`, keys `twin1/<c>\|product` and `twin2/<c>\|product` (`v1`'s, which the second paper reads: `validation/carriers/`) |
| the twin ceiling of every construct at every reference | `validation/paper1_v4/release/TWIN_CEILINGS_v4.json` |
| the checks, construct by construct (behind Table B.1) | `validation/paper1_v4/release/CHECKS_ALL_CONSTRUCTS_v4.csv` (188 constructs), `CHECKS_PER_PROMPT_v4.csv` (the 31 with single-prompt arrays); check 6 for the 169, `validation/paper1_v4/c22/all_p1/CHECK6_COMPANIONS.csv` |
| the profile of every construct that is read, both twins, at every reference | `profiles/<ref>/twin1/<construct>.npz` (`concept`, `concept_se`, `A_mean`, `A_raw`, `B_raw`) and `profiles/<ref>/twin2/<construct>.npz` (`concept`, `concept_se`); see step 5 |
| the twin unit of every construct at every reference | `validation/paper1_v4/release/TWIN_UNITS_v4.csv` |
| a full profile (the worked example: `For`, twin 1, final checkpoint) | `profiles/pretrain_iter_0484865/twin1/For.npz`: `concept`, `concept_se`; on the indented prompts `concept_indented`, `concept_se_indented` |
| the yardstick of that example | `record/pretrain_iter_0484865/twin1__C_cells.npz` |

Twelve constructs (`Assert`, `Delete`, `For`, `If`, `Import`, `ImportFrom`, `Match`, `Pass`,
`Raise`, `Try`, `While`, `With`) are read on their 480 indented prompts, because their word is a
different token at the top of a file. The other full profiles are not in the dataset (about
2,000 GB of stored means); step 4 records them again from the model's public checkpoints and the
battery, and step 5 computes them.

## The seven steps

The code is a chain of seven steps. Each step reads only what earlier steps wrote. Steps 1–6 each have a folder in the package `profilebattery/`; step 7 has scripts only. Scripts are in `experiments/` unless a path is given.

| step | name                                           | main folder                   | scripts                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ---- | ---------------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1    | **Inventory**: list the constructs             | `profilebattery/inventory/`   | `profilebattery/inventory/build.py` (run as `python -m profilebattery.inventory.build`)                                                                                                                                                                                                                                                                                                                                  |
| 2    | **Calibration**: count the corpus              | `profilebattery/calibration/` | `build_calibration.py`, `count_vocabulary.py`, `count_builtins.py`, `fit_core_weights.py`, `calibrate_a.py`                                                                                                                                                                                                                                                                 |
| 3    | **Generate**: make the prompts                 | `profilebattery/generate/`    | `build_battery.py`, `core_counts.py`, `b_subtypes.py`, `backfill_paper1.py`, `split_p1.py`, `redact_battery.py`, `v4/build_alt_v2.py`, `check_caps.py`, `size_c.py`, `relabel_access.py`, `audit_companions.py`                                                                                                                                                                                         |
| 4    | **Record**: record the model                   | `profilebattery/record/`      | `run_colab.py`, `checkpoint_inventory.py`, `run_s16.py`, `position_loss.py`, `loss_probe.py`, `run_sweep.py`, `checkpoint_schedule.py`, `scope_schedule.py`                                                                                                                                                                                                                 |
| 5    | **Profiles**: compute the profiles             | `profilebattery/profiles/`    | `compute_profiles.py`, `run_s15.py`, `v4/c18_indented.py`, `v4/c18_merge.py`                                                                                                                                                                                                                                                                                                                                                                                      |
| 6    | **Validation**: check them                     | `profilebattery/validation/`  | `atlas.py b1`, `twin_ceilings.py`, `recheck_per_prompt.py`, `check4_relative.py`, `check6_companions.py`, `check6_reweight.py`, `check6_turnover.py`, `band_held.py`, `licence_table.py`, `licence_tables.py`, `run_validation.py`, `build_carriers.py`; on the profile: `v4/c5_checks_on_profile.py`, `v4/c6_checks_per_prompt.py`, `v4/c7_check4.py`, `v4/c22_check6_indented.py`, `v4/c24_nulls_reweight.py`, `v4/c29_check6_turnover.py`, `v4/c4_resolution.py`, `v4/r4_tables_v4.py`                                                                                                                                    |
| 7    | **Results**: make the paper's results          | —                             | `atlas.py b2`–`b8b`, `construct_token_loss.py`, `ablation_pilot.py`, `ablation_full.py`, `ablation_stable.py`, `ablation_nats.py`, `ablation_ranks.py`, `ablation_splits.py`, `b10.py`, `b10v.py`, `b10_fit.py`, `b9_b10.py`, `probe_margins.py`, `c3_yardstick_nats.py`, `pooled_sets_169.py`, `figure1.py`, `figure1_small.py`, `figure_c1.py`, `core_curve.py`, `core_curve_by_kind.py`; for v4: `v4/c9`–`c12`, `c14`, `c15`, `c17`, `c20`, `c21`, `c23b`, `c25`–`c28` |
| —    | **Release**: document the dataset (not a step) | —                             | `record_size.py`, `irreplaceable.py`, `build_provenance.py` (`v1`); `v4/r5_battery_hashes.py`, `v4/r5_rebuild_check.py`, `v4/r5_provenance_v2.py`, `v4/r8_release_profiles.py`, `v4/r8_twin_units.py` (version 2)                                                                                                                                                                                                                                                                                                                                                              |

Scripts in `experiments/v4/` recompute, for Paper 1 version 4, numbers that the older scripts computed on π(A), on 720 prompts for the twelve, or with the faulty alternative set A. Each says in its docstring which older number it replaces. They are kept as a separate folder, so that `v1`'s numbers stay reproducible from the older scripts; the paper's Table D.1 names them by this path.

`atlas.py` appears in steps 6 and 7. Its subcommand `b1` is the licence (step 6); `b2`–`b8b` are the readings (step 7). The plan is to split `b1` into a script of its own.

**How the steps differ.**
- **Steps 1–3 never touch the model.** They build the input, §3 of the paper.
- **Step 4 is the only step that runs the model.** It needs a GPU. It recorded 2,022 GB, which is not released except for one worked example.
- **Steps 5–7 run on a laptop.** The dataset holds the carrier sets of every construct at all 61 references, so most of steps 6 and 7 run from the dataset alone.

---

## Each step: what is done, input, code, output

Paths in *Input* and *Output* are inside the dataset `AtlasOpenCoder`, unless they name another source.

### Step 1 — Inventory: list the constructs

**What the step is for.** It fixes which constructs of Python the study covers, and records for each one the facts later steps need. The list is taken from Python's own grammar, not chosen by hand. So the question "why these constructs?" has a checkable answer: every grammar element that appears as text in code, and every built-in name.

**What a "token" means here.** In this step a token is a word or symbol of Python itself: `for`, `return`, `[`, `+`, `len`. No model tokenizer is used, so the inventory is the same for any model that reads Python. The model's tokenizer comes in at step 3. There each prompt's read site is located among the tokenizer's pieces, and the read-site gate (paper §4.1, A.4) keeps only the constructs whose word reliably becomes the same piece: 169 of the 188.

**What is done**
1. **Read the grammar.** It parses CPython 3.12.13's grammar file, the file from which Python builds its `ast` module.
2. **Drop what has no text of its own.** Predicate R excludes 48 grammar types, each with the reason that excluded it:
   - context markers (`Load`, `Store`, `Del`);
   - operator classes, folded into `BinOp`, `BoolOp`, `UnaryOp` and `Compare`;
   - the whole-file wrappers (`Module`, …);
   - helpers (`ExceptHandler`, `TypeIgnore`);
   - pure wrappers (`Expr`, `MatchValue`, `MatchSingleton`).
3. **Add the built-in names**, the public names of Python's `builtins` module. The six that Python's startup adds (`exit`, `quit`, `help`, …) are left out.
4. **Describe each construct** (see *One entry* below).
5. **Check completeness.** Every Python keyword must belong to some construct, and every builtin must be accounted for. It also lists the grammar constructs that no generator family can build.

Result: 63 grammar elements + 143 built-in names = **206 constructs**. Of these, 18 have no generator family and are not studied, which leaves **188**. Most of the 18 are syntax too new for the reference corpus:
- `match` patterns (`Match*`), from Python 3.10;
- `TryStar`, from 3.11;
- `TypeVar`, `ParamSpec`, `TypeVarTuple`, `TypeAlias`, from 3.12.

The rest have no word of their own or no family: `Name`, `Constant`, `Await`, `Yield`, `YieldFrom`, and f-strings (`JoinedStr`, `FormattedValue`).

**Input**
- `inventory/Python-3.12.13.asdl` (dataset): the grammar file.
- Python's `keyword` and `builtins` modules, read from the running interpreter. Run under Python 3.12: another version has other builtins.

**Code.** No script in `experiments/`; the step runs as `python -m profilebattery.inventory.build`.

| file                                      | what it does                                                                                 |
| ----------------------------------------- | -------------------------------------------------------------------------------------------- |
| `profilebattery/inventory/build.py`       | puts everything together, writes the inventory, prints the counts and the completeness check |
| `profilebattery/inventory/asdl.py`        | reads the grammar file: each type and its constructors                                       |
| `profilebattery/inventory/predicate_r.py` | the exclusion rule: which constructors are kept, and the reason for each one dropped         |
| `profilebattery/inventory/tokens.py`      | each construct's word, its other words, and which constructs share a word                    |
| `profilebattery/generate/families.py`     | (step 3's folder) which generator family builds each construct                               |
| `profilebattery/generate/bpool.py`        | (step 3's folder) the kinds of set B prompt each construct admits                            |
| `profilebattery/paths.py`                 | where the dataset is                                                                         |

**The flow.** `build.py` is the only entry point and calls the others in this order. Apart from that, only `predicate_r.py` depends on another file: it uses the types that `asdl.py` returns.

```
build.py
  1  paths.py              where the dataset is
  2  asdl.py               reads inventory/Python-3.12.13.asdl: every type and its constructors
  3  predicate_r.py        keeps 63 constructors, excludes 48 with reasons        (uses 2)
  4  generate/families.py  the generator family of each construct
  5  tokens.py             the 143 built-in names; for each construct its word,
                           its other words, and the constructs sharing the word
  6  generate/bpool.py     set B's subtypes for each construct
  7  build.py              assembles the entries, runs the completeness check,
                           writes inventory/inventory_v2.json
```

Step 1 uses step 3's code but none of its output. The inventory records in advance what the generator can build. Importing `generate/families.py` and `generate/bpool.py` loads most of `profilebattery/generate/`, so step 1 cannot run without the generator's code installed.

**Output:** `inventory/inventory_v2.json` (dataset). It holds:

| part | what it holds |
|---|---|
| `python_version`, `asdl_sha256` | the Python version, and a fingerprint of the grammar file used |
| `counts` | 63 grammar constructs, 143 builtins, 206 in all, 48 excluded |
| `excluded` | each excluded grammar type with its reason, e.g. `Load`: "context marker" |
| `verification` | the completeness check: 35 of 35 keywords mapped, no builtin unaccounted for, the 18 constructs without a family |
| `constructs` | one entry per construct |

The copy at dataset tag `v1` has two more fields in each entry. `v1` holds labels from an earlier project; nothing reads it. The builder of this version no longer writes it; the dataset's file is unchanged, because `v2` changes no file of `v1`. `tier` holds the pilot's deep/shallow label, written later by `assign_tiers.py`; Paper 1 does not use it, and whether to drop it is open. `counts` there also carries `deep: 76, shallow: 130`.

**One entry, field by field: `For`**

| field | value | meaning |
|---|---|---|
| `member_kind` | `ast-node` | part of Python's grammar; the other kind is `builtin`, a name like `len` |
| `asdl_type` | `stmt` | a statement, in the grammar's own terms; `ListComp` is an `expr`, an expression |
| `token` | `for` | the word that is read: the model's neurons are read at its position |
| `tokens` | `for`, `in`, `else` | every word the construct can use; only `token` is read |
| `siblings` | `AsyncFor`, `DictComp`, `GeneratorExp`, `ListComp`, `SetComp` | other constructs with the same word. Seeing `for` does not say which construct it is. A sibling is also a set B prompt: the same word doing another job |
| `contrast_class` | `keyword-token` | the kind of word: a keyword, a built-in name (`named-builtin`), or a symbol or no word (`structural`) |
| `frame_class` | `header+suite` | what a valid prompt must put around it: a header line ending in `:` and an indented body. Others: `requires function` (`return`), `requires loop` (`break`) |
| `components` | `Break`, `Continue` | companions the construct's own syntax brings; they do not count against the cap on companions |
| `b_subtypes` | `string`, `comment`, `docstring`, `identifier` | how set B shows the word without the construct: in quotes, in a comment, in a docstring, at the start of a name (`for_each`). Builtins add `dict_key`, `call_arg`, `annotation` |
| `verifier` | `ast-node` | how a prompt is checked to contain the construct: parse it and look for the node. Builtins are checked by `name` |
| `a_family` | `compound` | the generator family that builds set A: `compound`, `simple`, `expressions`, `comprehensions` or `builtin`. Empty for the 18 not studied |

The field names come from the method's design of 19 Sep 2026. `siblings` was added when the tokens were written out.

**Paper:** §3.1, A.1.

### Step 2 — Calibration: count the corpus

**What the step is for.** A prompt with invented names and nothing around the construct is unlike the code the model learned from. So the generator (step 3) fills every prompt from real code: names and integers at their real frequencies, companions at their real rates, real blocks of code before the construct. This step measures those quantities once, in a public corpus, and stores them as tables. It then uses the tables to tune two settings of the generator: how often each kind of core is drawn, and how often each companion is added to set A.

**The reference corpus.** OpenCoder's training data was not released, so a public corpus stands in for it: `codeparrot-clean`, Python files from GitHub collected before 2022.
- Three of its training shards (1, 18, 36) are read: 300,000 files.
- 253,398 parse as Python 3.12 and are used. 46,601 do not parse, and one is skipped as too large.
- The used files hold 2.42 billion characters, about 0.55 billion tokens.
- One file, `codeparrot-clean-valid`, is held out and never read here.

It is a stand-in. It is Python only and older, while the model read 607 languages (paper §3.1).

**What is done**
1. **Walk every file once** (`build_calibration.py`). Each file is parsed, and every occurrence of an inventory construct is recorded with:
   - its scope (module, function, method, class);
   - its nesting depth and its length;
   - the other constructs around it (its *companions*);
   - for some constructs, which variant of the construct it is (a `for` over `range(...)` or over `.items()`).

   Each file is also assigned to one of five domains if it uses that domain's anchor words: finance, biology, gaming, physics, e-commerce.
2. **Turn the walk into tables.**
   - Counts per construct: per file, per thousand characters, per thousand tokens.
   - Scope shares and depth distributions.
   - The 25 commonest companions of each construct.
   - Names per domain, kept only if at least 3 times more frequent in that domain than elsewhere and found in at least 8 files of it.
   - The types of literal, and integer values with their frequencies.
   - A pool of real 3-line code blocks for padding.
   - The expected exposure of each construct by training checkpoint.
3. **Measure characters per token** with OpenCoder's tokenizer (4.38). This is the only use of anything from the model in this step: the tokenizer, not its weights.
4. **Count the rest of the vocabulary** (`count_vocabulary.py`): function names, attribute names and class names, per domain, by the same rules.
5. **Count the builtins** (`count_builtins.py`). The walk counts the 63 grammar constructs. The 143 built-in names are counted separately, as `Name` nodes carrying that name.
6. **Tune the generator** (`fit_core_weights.py`, `calibrate_a.py`). Both render set A prompts with the generator's code from step 3 and compare them with the corpus.
   - `fit_core_weights.py` chooses how often each variant of a core is drawn, so that the prompts' companion rates match the corpus. Every variant keeps at least 5%.
   - `calibrate_a.py` sets the probability of adding each companion, then measures how far set A still is from the corpus, before and after.

**Input**
- The `codeparrot-clean` training shards 1, 18 and 36, downloaded from the Hugging Face Hub by `corpus.py`.
- OpenCoder's tokenizer, from `OpenCoder-LLM/OpenCoder-1.5B-Base-Checkpoints`, revision `pretrain_iter_0008000`.
- Step 1's **code**, not its file. `walk.py` rebuilds the list of the 63 grammar constructs from the grammar, by calling `inventory/asdl.py` and `inventory/predicate_r.py`; it does not read `inventory_v2.json`. The built-in names come from Python's `builtins` module, less `inventory/tokens.py`'s six startup names.
- For step 6 only, step 3's generator code (`generate/families.py`, `menu.py`, `matching.py`, `calibrated_menu.py`, `weights.py`, `compound.py`). Like step 1, step 2 uses step 3's code but none of its output.

**Code**

| file | what it does |
|---|---|
| `profilebattery/calibration/corpus.py` | names the corpus and the three shards, downloads a shard, reads its files; names the held-out file |
| `profilebattery/calibration/walk.py` | one walk over a file's syntax tree, one record per construct occurrence: scope, depth, span, companions, variant |
| `profilebattery/calibration/tables.py` | adds each file's records to running counts and samples. Holds the five domains' anchor words, the rules for domain names, and a set of declared nouns used where a domain has too few |
| `experiments/build_calibration.py` | runs the walk over the three shards, measures characters per token, writes 14 tables and a manifest of their hashes |
| `experiments/count_vocabulary.py` | the function, attribute and class names per domain, from shards 1 and 18 |
| `experiments/count_builtins.py` | how often each built-in name occurs, from shard 1 |
| `experiments/fit_core_weights.py` | the weights of each core's variants |
| `experiments/calibrate_a.py` | the companion probabilities for set A, and the remaining gap to the corpus |

**The flow.** Five scripts, run in this order. The first three only read the corpus. The last two build set A prompts with the generator, so they need the tables the first two wrote.

```
1  build_calibration.py   corpus.py → walk.py → tables.py, then OpenCoder's tokenizer
                          walk.py also uses inventory/asdl.py, inventory/predicate_r.py
                          (the construct list) and generate/audit.py (which companions to count)
                          → 14 tables, MANIFEST.json
2  count_vocabulary.py    corpus.py                       → vocabulary.json
3  count_builtins.py      corpus.py, inventory/tokens.py  → builtin_rates.json
4  fit_core_weights.py    the generator, cores spread evenly over variants;
                          companions.json, construct_rates.json, the name tables
                                                          → core_weights.json
5  calibrate_a.py         the generator, now with core_weights.json; companions.json
                                                          → a_calibration.json
```

**Why the order matters**
- **Run 1 and 2 before 4 and 5.** The generator uses the real names only if both `identifiers.json` (from 1) and `vocabulary.json` (from 2) exist. Otherwise it falls back to a stub menu of declared words. It marks that menu `PROVISIONAL`, but it does not stop.
- **Run 4 before 5.** `calibrate_a.py` builds its cores through `generate/weights.py`, which reads `core_weights.json`.
- **4 does not depend on its own earlier output.** It measures each variant with the cores spread evenly (`weights.balanced()`). Before this fix of 1 Oct, the fit read the weights of its previous run and gave a different answer each time it was run.
- **3 is independent** and can run at any point.

**Output**, in `calibration/` (dataset). Each file, and who reads it:

| file | what it holds | read by |
|---|---|---|
| `corpus.json` | what was read: shards, files, parsed, skipped, characters, characters per token, files per domain | no script; the paper's A.1 quotes it |
| `construct_rates.json` | each grammar construct's frequency | `build_battery.py`, `generate/matching.py`, `split_p1.py` |
| `builtin_rates.json` | each built-in name's frequency | `split_p1.py` |
| `companions.json` | each construct's 25 commonest companions | the generator (`matching.py`); check 6; `audit_companions.py` |
| `scope.json` | each construct's shares of module, function, method and class scope | no script; the paper's §3.2 shares (62%, 34%, 4%) were read from it by hand |
| `depth.json` | each construct's nesting depths | `generate/bpool.py`, `atlas.py` |
| `identifiers.json` | names per domain | the generator (`calibrated_menu.py`) |
| `vocabulary.json` | function, attribute and class names per domain | the generator (`calibrated_menu.py`) |
| `literals.json` | literal types and integer values | the generator (`calibrated_menu.py`) |
| `padding_pool.json` | real code blocks to put before the construct | the generator (`calibrated_menu.py`) |
| `core_weights.json` | the weight of each core variant | the generator (`generate/weights.py`) |
| `a_calibration.json` | set A's companion probabilities, and the gap before and after | `build_battery.py`, `generate/matching.py` |
| `core_axis_rates.json`, `length_bands.json`, `identifiers_raw_top.json`, `exposure.json` | variant rates, construct lengths, raw top names, expected exposure by checkpoint | no later step of Paper 1 |
| `MANIFEST.json` | the hash of each table `build_calibration.py` wrote | — |

`calibration/` holds nine more files written by other steps or other work. `c_sizing.json` belongs to step 3 and `checkpoints.json` to step 4. `tier.json` is the pilot's. `post310.json`, `complexity_labels.json`, `ess.json`, `exposure_multiplier.json` and `exposure_pieces.json` are not used by Paper 1. `post310.json` holds counts of the newest syntax in OpenCoder's annealing data. The paper's statement that this syntax "occurs zero times in the reference corpus" comes from `construct_rates.json`, not from it.

**Things to know**
- **The built-in names were counted on one shard** (100,000 files, 85,233 parsed). The grammar constructs were counted on three. Rates per file are comparable; raw counts are not.
- **Not everything in a prompt is from the corpus.** Floating-point numbers, strings and some names are declared, not measured (paper §3.2, A.2). So are the five domains' anchor words and their fallback nouns, which are written in `tables.py`.

**Paper:** §3.1, §3.2, A.1, A.2.

### Step 3 — Generate: make the prompts

**What the step is for.** It builds the battery: every prompt the model is later run on. A reading is only as good as the prompts it is made from, so this step is where §3 of the paper happens. It decides what varies, what is fixed, and what is filled from real code.

**The sets, for each of the 188 constructs**
A prompt of set A has three parts (paper §3.2): the *core*, the construct with its fields filled in one way; the *general structure*, fixed in advance (one of five vocabularies, labelled finance, biology, gaming, physics and e-commerce; the scope, module, function or method; and the code in front, none, about three lines or about six); and the *contents*, drawn when the prompt is made (the names, numbers, strings and lines in front, and the companions beside the construct). The code calls a general structure with one of its two draws of contents a *cell* or *place* (`Cell(domain, scope, padding, draw)`): 5 × 3 × 3 × 2 = 90.

- **A**: the construct in its role. 8 cores × 45 general structures × 2 draws = 720 prompts.
- **B**: the construct's word *out of* its role, 720 prompts. Five shared shapes (the word in a string, a comment, a docstring, a name, and so on) and four sibling cores (the same word doing another construct's job) are put in the same 90 cells. The surplus is then cut to 720, so that B's read sites fall at the same positions as A's.
- **C**: ordinary code with no construct chosen, 1,000 prompts per twin. It sets the unit of the reading (the *yardstick*).
- **Two twins.** Everything is built twice, independently. Each twin draws its own eight cores (seed 11 or 23), its own contents and its own C.
- **The alternative set A** (`alt`; the code calls it the *second filling*): twin 1's eight cores with their contents drawn by other rules, 60 prompts per construct, each core taking 7 or 8 of them. The rules: the less frequent half of each vocabulary table (by corpus weight), uniform integers and string lengths, the second half of the padding pool, wider floats. Check 4 uses it. **Version 2 corrects it**: in `v1` a `break` left only the inner loop, so core 1 filled 90 prompts and core 2 thirty before the cut to 60, and cores 3–8 none: every set held 2 cores; and the "less frequent half" was the second half in table order. The corrected set is `phase_battery_v4/alt/`, built by `experiments/v4/build_alt_v2.py` (`build_battery.build_alt`); the twins and set C are unchanged.
- **Control sets** (`CTL`): one control per A prompt, for the 11 constructs that have one. They hold no read site, and serve the loss readings, not Paper 1's profiles.

In all: 569,270 prompts. Per twin, A 135,360, B 135,360 and C 1,000. Control sets: 7,230 in twin 1 and 7,320 in twin 2. Alternative set A: 11,280. Tokens: 33,297,485 with the corrected alternative set A (33,271,350 in `v1`; its mean length is 58.1 tokens, against 55.8).

**What is done**
1. **Check set B's companion cap** (`check_caps.py`). The probability of each companion garnish in B is fitted on one twin and checked on the other, at each read site. Written to `probe/caps.json`.
2. **Size set C** (`size_c.py`). For each candidate size it reports how thin the thinnest yardstick cell is; 1,000 was chosen.
3. **Build the battery** (`build_battery.py --all --out <phase_battery>`). First it checks the read site of every construct: does the construct's word become the same tokenizer piece in every prompt? It refuses to build if any construct reads more than one piece, unless `--allow-mixed` is passed; the paper's battery needed it for its symbols. Then, for each twin and construct, it:
   - draws 8 cores and assembles them in the 90 cells, giving A;
   - builds and matches B;
   - builds the controls;
   - computes each set's loss floors.

   Then it builds each twin's C, then the alternative set A. It writes every set with full metadata: the core, the cell, the seed, the read site as a token index, the B subtype. Last it writes the content hashes and a manifest.
4. **Relabel in place** (`relabel_access.py`). It corrected one field (`axes.access`) of the released battery without regenerating it, and wrote a hash per set. The prompt text was not changed.
5. **Summarise the battery.**
   - `split_p1.py` counts which constructs pass the read-site gate (169 of 188) and makes the pre-registered split.
   - `core_counts.py` counts how many distinct cores each construct could have.
   - `backfill_paper1.py`, then `b_subtypes.py`, describe set B: its grid, and what its prompts are made of.
   - `audit_companions.py` writes the A-against-B companion table that check 6 reads.

**Input**
- Step 1's `inventory/inventory_v2.json`. `build_battery.py` reads each construct's `token` from it.
- Step 2's `calibration/` tables, through the menu: names, vocabulary, integers, padding blocks, companion rates, core weights, `a_calibration.json`.
- `probe/caps.json`, from task 1 above.
- OpenCoder's tokenizer (`OpenCoder-LLM/OpenCoder-1.5B-Base-Checkpoints`, revision `pretrain_iter_0008000`). It is used to locate each read site and for the read-site gate. The model's weights are not used.

**Code: `profilebattery/generate/`**, by role:

| file | what it does |
|---|---|
| **The menu** | |
| `menu.py` | the generator's menu: every word and number a core needs, chosen through one interface; the 5 domains and 3 scopes; a stub of declared words |
| `calibrated_menu.py` | the menu filled from step 2's tables, recording per slot and domain whether a value came from the corpus or a declared fallback |
| `alternative_menu.py` | the second menu, for the second filling (check 4): the less frequent half of each vocabulary table by corpus weight, uniform literals, the second half of the padding pool, wider floats |
| **The cores** | |
| `core.py` | what a core is; `spread()` picks n distinct combinations of a construct's variants |
| `weights.py` | which variants are drawn by corpus weight and which are balanced; reads `core_weights.json` |
| `families.py` | which family builds each construct; also routes a sibling's A cores into B |
| `compound.py` | family 1: `for`, `while`, `if`, `with`, `try`, `def`, `class`, `match` |
| `simple.py` | family 2: simple statements; `return`, `break` and others get the function or loop they need |
| `expressions.py` | family 3: expressions in operand position |
| `comprehensions.py` | family 4: the four comprehensions |
| `builtins_family.py` | family 5: the 143 built-in names, by how they are called |
| `hosts.py` | the statement an expression sits in, varied across cores |
| **Assembly** | |
| `assemble.py` | puts a core in its place: scope frame, code before, formatter, check that the construct is there |
| `align.py` | turns the construct's position in characters into the token index the model reads at |
| `garnish.py` | the companion statements that can be added before or after a construct |
| `matching.py` | fits the probability of each garnish so that B's companions match A's |
| `audit.py` | counts which constructs a set's prompts actually contain, by parsing |
| `seeds.py` | `stable_seed`: one seed per prompt from its twin, core and place |
| **Sets B and C** | |
| `bpool.py` | the shared B shapes, parameterised by the word |
| `cset.py` | set C, generated without regard to any construct |
| **Writing** | |
| `battery.py` | the record of each prompt, the matching of B's read-site positions to A's, writing the sets |
| **For the loss readings, not Paper 1's profiles** | |
| `positions.py` | the positions in a prompt where the next token is forced or depends on the construct |
| `controls.py` | the control set for each A prompt |
| `floors.py` | the loss floor at each such position |
| `scopeuse.py` | later uses of a name the construct binds |
| `twouse.py` | the two uses of `for` and `if` (statement and expression) |

`natural.py` is also in the folder. It builds a sample of real code that Paper 1 does not use, and is to be removed.

**Scripts**

| script | what it does |
|---|---|
| `check_caps.py` | fits B's companion garnishes per read site, one twin against the other → `probe/caps.json` |
| `size_c.py` | the size of C against its thinnest yardstick cell → `calibration/c_sizing.json` |
| `build_battery.py` | builds the battery → `phase_battery/` |
| `relabel_access.py` | corrected `axes.access` in place and wrote the hashes → `CONTENT_HASHES.json` |
| `split_p1.py` | the read-site gate (169 of 188) and the pre-registered split → `validation/battery/SPLIT.json` |
| `core_counts.py` | the number of possible cores per construct, 42 (`Starred`) to 1,280 (`For`), median 210 → `CORE_COUNTS.{json,md}` |
| `backfill_paper1.py` | set B's grid by scope and padding → `SET_GRIDS.json` |
| `b_subtypes.py` | what each B set is made of, and whether B reuses A's cores → `B_SUBTYPES.{json,md}` |
| `audit_companions.py` | the A-against-B companion table → `probe/companions.json` |
| `redact_battery.py` | the released battery: six third-party email addresses from the padding pool replaced by `user@example.com`, read-site indices recomputed and checked per prompt → a staging copy for the dataset; `--battery` chooses the battery folder |
| `v4/build_alt_v2.py` | the corrected alternative set A alone → `phase_battery_v4/` (188 sets, `CONTENT_HASHES.json`, `MANIFEST.json`) |

**The flow**

```
1  check_caps.py        generator + step 2 tables                      → probe/caps.json
2  size_c.py            generate/cset.py, profiles/cells.py            → calibration/c_sizing.json
3  build_battery.py     tokenizer, inventory_v2.json, step 2 tables,
                        a_calibration.json, probe/caps.json, |C| = 1,000
                        for each twin: for each construct: A → B → controls → floors
                        then C for the twin; then the alternative set A → phase_battery/
4  relabel_access.py    phase_battery/                                 → CONTENT_HASHES.json
5  split_p1.py          phase_battery/, tokenizer, construct and builtin rates,
                        complexity_labels.json                         → SPLIT.json
   core_counts.py       the generator's families                       → CORE_COUNTS
   backfill_paper1.py   phase_battery/                                 → SET_GRIDS.json
   b_subtypes.py        phase_battery/, SET_GRIDS.json                 → B_SUBTYPES
   audit_companions.py  the generator                                  → probe/companions.json
```

Tasks 1 and 2 must come before 3; the summaries in 5 come after it. Several of the summaries import helpers from `atlas.py` (paths, provenance), not results.

**Output**

| file (dataset)                                                                      | what it holds                                                                                                                                                       |
| ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `phase_battery/twin1/`, `phase_battery/twin2/`                                      | per construct `<construct>_A.jsonl.gz` and `_B.jsonl.gz`, 11 `_CTL.jsonl.gz`, and one `C.jsonl.gz`: 388 files per twin                                              |
| `phase_battery/alt/`                                                                | the alternative set A as `v1` built it (2 cores), `<construct>_A.jsonl.gz`, 188 files. No number of version 4 reads it                                              |
| `phase_battery_v4/alt/`                                                             | the corrected alternative set A, 188 files, with `CONTENT_HASHES.json` (as recorded), `RELEASED_HASHES.json` (as released, redacted), `MANIFEST.json`, `REDACTION.json`. New in version 2 of the dataset |
| `phase_battery/CONTENT_HASHES.json`                                                 | a hash of the prompt texts of every set; the whole battery's hash is `570b42db…`                                                                                    |
| `phase_battery/MANIFEST.json`                                                       | how it was built: 720 per set, 90 cells, 8 cores, both twins, 188 constructs, the menu's sources, the loss floors                                                  |
| `probe/caps.json`, `probe/companions.json`                                          | the companion fits and the companion table                                                                                                                          |
| `calibration/c_sizing.json`                                                         | the sizing of C                                                                                                                                                     |
| `validation/battery/SPLIT.json`                                                     | the gate's outcome and the pre-registered split                                                                                                                     |
| `validation/paper1/CORE_COUNTS.{json,md}`, `B_SUBTYPES.{json,md}`, `SET_GRIDS.json` | the summaries the paper quotes in §3.2, §3.5 and A.2                                                                                                                |

`battery/` in the dataset is the pilot's battery of 30 constructs, built by the same script without `--all`. Paper 1 does not read it.

**Things to know**
- **Rebuilding.** The battery rebuilds from its seeds. In December 2026 `build_battery.py --all --allow-mixed` was run under **Python 3.12.13 and `black` 26.5.1**, and all 776 sets of the two twins (A, B, C and the controls) reproduced the stored content hashes exactly. Of the 188 sets of the corrected alternative set A, 184 reproduce `phase_battery_v4`'s hashes; the other four are the sets of the next point. `v4/r5_rebuild_check.py` compares a rebuild with the stored hashes (`validation/paper1_v4/r5/R5_REBUILD.json`). The statements in `relabel_access.py`, `irreplaceable.py` and `run_sweep.py` that the battery cannot be regenerated are out of date.
- **The versions matter.** Without `black` installed every prompt fails the validity check silently and the sets come out empty. Between Python 3.12 and 3.13, four built-in sets of the alternative set A (`bool`, `frozenset`, `set`, `zip`) draw different padding and names, most likely because the reserved-name list is `dir(builtins)` (not confirmed). The corrected alternative set A of record was built under Python 3.13 on Colab; its hashes are those in `phase_battery_v4/CONTENT_HASHES.json`.
- **Redaction.** The recorded battery keeps six third-party email addresses that the padding pool carries; the released battery replaces them (`redact_battery.py`): 1,927 prompts in `v1` (1,909 in the twins, 18 in `v1`'s alternative set A), and 28 of the corrected alternative set A. The recording was made on the unredacted text. `v4/r5_battery_hashes.py` checks that the recorded battery hashes to `570b42db…`, that the released one differs from it only in the redacted sets, and that the local copy is the published tag (`validation/paper1_v4/r5/R5_BATTERY_HASHES.json`).
- **The battery's hash** is `570b42db…` for the recorded battery of `v1`, which the paper prints; with the corrected alternative set A in place of `v1`'s, `06780bea…`.
- **The read site is located with the tokenizer here, not at recording.** Each prompt carries its token index, so step 4 does not recompute it.

**Paper:** §3.2–§3.5, A.2, A.3; the read-site gate, §4.1 and A.4.

### Step 4 — Record: record the model

**What the step is for.** It is the only step that runs the model. It runs OpenCoder-1.5B on every prompt of step 3, at every reference, and stores what the neurons do at each prompt's read site. Everything after this step works from that record and never runs the model again, except for the removal test (step 7).

**The references.** 61 in all: 59 training checkpoints of OpenCoder-1.5B and 2 untrained models. An untrained model is the architecture built from the public config with random weights and a recorded seed. It is a null: no released checkpoint is early enough to serve as a starting point, since the earliest is 4.19 B tokens in.

**What is done**
1. **Fix the references.**
   - `checkpoint_inventory.py` lists all 510 branches of the checkpoint repository and checks that each carries weights, where it sits on the token axis, and which branch it is on.
   - `checkpoint_schedule.py` chooses the 59 checkpoints and their order, and records the shape of the learning-rate schedule. It lists the branches from the Hub itself; it does not read `checkpoint_inventory.py`'s output.
   - `scope_schedule.py` decides which constructs get the extra accumulators kept by scope (module, function, method), at which references. It is computed from the battery and the tokenizer and written with the battery's hash.
2. **Record one reference** (`run_sweep.py`). For each set it runs the model and reads three things at the read site, all in the same pass (`hooks.py`):
   - **the neurons**: the 6,144 inputs to each layer's down-projection, the gate after its nonlinearity times the up-projection. This is what the profile reads;
   - the MLP block's output, 2,240 wide;
   - the residual stream after the layer.

   Sets A and B (and the alternative set A) are read at the read site stored with each prompt; nothing recomputes it. Set C is read at every position, and each position is added to one of the 20 yardstick cells (position band × token class) on the fly.
3. **Store means, not prompts** (`store.py`). For each core and each cell it keeps a running mean and spread, in raw units. Accumulators are per core so that the bootstrap in step 5 can resample cores. Activations on single prompts are kept only at four checkpoints:
   - the neurons, for the constructs in `validation/battery/PER_PROMPT_SUBSET.json` (the 31 of checks 2, 3, 7a and 7b). The list was made once, on 2 Oct, by the rule and seed written in the file (15 mandatory constructs and 17 built-in names drawn in P₁'s proportion of one-piece to multi-piece, seed 20261002); the script that drew it was not kept, and the draw could not be reproduced;
   - the residual stream, for the 169 constructs that pass the gate (the probe of step 7). The probe reads 164 of them: `dict`, `list`, `set`, `slice` and `tuple` are stored under the stem `<name>__builtin` and were missed. For the same reason `tuple` is missing from the 31 with neurons on single prompts (`PER_PROMPT_SUBSET.json` lists 32).
4. **Run all references** (`run_colab.py`). It checks the GPU at the start, records one reference at a time with `run_sweep.py`, uploads each to the Hub as it is finished, and resumes from what is already uploaded.
5. **Record the loss** (the removal branch). A second pass reads the model's loss, not its activations, at chosen positions:
   - `loss_probe.py` reads the loss at every offset from the construct's word, at two references;
   - `position_loss.py` reads it at positions named by class and token (obliged, governed, scope), not by offset, and so also covers the control sets, which have no construct word;
   - `run_s16.py` runs `position_loss.py` at all 61 references.

**Input**
- Step 3's battery, `phase_battery/`.
- OpenCoder-1.5B's checkpoints, `OpenCoder-LLM/OpenCoder-1.5B-Base-Checkpoints`, 59 branches.
- `validation/schedule/CHECKPOINTS.json`, `validation/battery/SCOPE_SCHEDULE.json`, `validation/battery/PER_PROMPT_SUBSET.json` and `validation/battery/SPLIT.json` (step 3).

**Code: `profilebattery/record/`**

| file | what it does |
|---|---|
| `hooks.py` | the three hooks: the neurons (before the down-projection), the MLP output, the residual stream |
| `sweep.py` | the sweep: reads sets A, B and alt at their stored read sites, and set C at every position binned into the 20 cells; builds the untrained model |
| `store.py` | stores a running mean and spread per core and cell, in raw units; single prompts only where asked |
| `remote.py` | reads a record held on the Hub, fetching only the files the manifest says are needed |

It also uses `profilebattery/profiles/cells.py` (step 5's folder) for the 20 cells.

**Scripts**

| script | what it does |
|---|---|
| `checkpoint_inventory.py` | lists the 510 branches and checks each → `calibration/checkpoints.json` |
| `checkpoint_schedule.py` | the 59 checkpoints and their order → `validation/schedule/CHECKPOINTS.json` |
| `scope_schedule.py` | which constructs keep accumulators by scope, at which references → `validation/battery/SCOPE_SCHEDULE.json` |
| `run_sweep.py` | records one reference → `record/<ref>/`; `--battery` records another battery folder, `--no-per-prompt` keeps accumulators only |
| `run_colab.py` | runs `run_sweep.py` over all references, uploads each, resumes |
| `loss_probe.py` | the loss at each offset from the construct's word → `validation/loss/` |
| `position_loss.py` | the loss at positions named by class and token, for one reference |
| `run_s16.py` | runs `position_loss.py` at all 61 references |

**The flow**

```
1  checkpoint_inventory.py   the Hub's branches                   → calibration/checkpoints.json
   checkpoint_schedule.py    the Hub's branches                   → CHECKPOINTS.json
   scope_schedule.py         phase_battery/, tokenizer            → SCOPE_SCHEDULE.json
2  run_colab.py              CHECKPOINTS.json; for each reference:
     run_sweep.py              phase_battery/, SCOPE_SCHEDULE.json,
                               PER_PROMPT_SUBSET.json, SPLIT.json,
                               record/sweep.py → hooks.py, store.py  → record/<ref>/
3  loss_probe.py             phase_battery/, two references       → validation/loss/
   run_s16.py → position_loss.py   phase_battery/ (A and CTL), all 61   → the loss by position
```

The three schedules must exist before the sweep. `checkpoint_inventory.py` is not needed by any later script: nothing reads `calibration/checkpoints.json`.

**Output**

| file (dataset) | what it holds |
|---|---|
| `record/<ref>/` | per set, per core and cell: running means and spreads of the neurons, the MLP output and the residual stream; single-prompt arrays at four references. About 2 TB in all. Only three files are released: `twin1__For_A_acc.npz`, `twin1__For_B_acc.npz` and `twin1__C_cells.npz` at `pretrain_iter_0484865`, the worked example |
| `validation/schedule/CHECKPOINTS.json` | the 59 checkpoints, their tokens and branch |
| `validation/battery/SCOPE_SCHEDULE.json` | the scope schedule |
| `calibration/checkpoints.json` | the 510 branches and whether each is usable |
| `validation/loss/{CORE,FAST,PROBE}_<ref>.json` | the loss by offset, at `pretrain_iter_0001000` and `0020000` |

**Things to know**
- **Recording can be repeated from the release**: `run_sweep.py` is in version 2. Run it as a module (`python -m experiments.run_sweep`), or the package is not found.
- **The corrected alternative set A was recorded** at `pretrain_iter_0484865` only, with `run_sweep.py --battery phase_battery_v4 --no-per-prompt`: 188 sets, 2.5 GB of accumulators. The recorder's per-set `prompt_sha256` matches the set's hashes for all 188. The `alt` recordings at the other 60 references are of `v1`'s set and no number of the present paper reads them. Like the other stored means, the 2.5 GB are not in the dataset; check 4's result is (`validation/paper1_v4/c7/`).
- **`PER_PROMPT_SUBSET.json` has no writer** (see above). It is read by `run_sweep.py`, `run_colab.py`, `recheck_per_prompt.py`, `b9_b10.py` and `b10v.py`. `tuple` is listed but has no single-prompt arrays, so 31 constructs have them.
- **`watched.py`** (step 6's folder) holds the three numbers `run_colab.py` meant to check after each reference. Its own docstring says they were never computed: `run_sweep.py` writes no such key, so the check always passed.

**Paper:** §4.1, A.4, A.5; the loss, §6.2 and C.1.

### Step 5 — Profiles: compute the profiles

**What the step is for.** It turns the record into profiles: for each construct, twin and reference, one number per neuron that says how differently the neuron behaves when the construct is present (set A) than when only its word is (set B), in units of the neuron's ordinary spread on code (set C).

**What is done**
1. **Build the yardstick** (`yardstick.py`). From set C's accumulators, for each reference, layer and of the 20 cells, the mean μ₀ and spread σ₀ of every neuron. A cell is a position band (how far into the prompt) × a token class (what kind of token). The spread is floored smoothly, σ₀ ← √(σ₀² + (ε · median σ₀)²), so that neurons quiet on ordinary code do not get huge values.
2. **Standardise each prompt in its own cell** (`profile.py`). A read site is compared with C at the same kind of position: z = (x − μ₀(cell)) / σ₀(cell).
3. **Average.** π(S) is the mean of z over a set S, with a standard error per neuron, a median (to flag neurons where mean and median disagree), and a bootstrap that resamples **cores**, not prompts, because prompts from one core are not independent.
4. **Take the difference.** The concept profile is π(A) − π(B), 24 layers × 6,144 neurons.
5. **Scope.** Every construct also gets a profile per scope (module, function, method), from the scope accumulators (`scoped.py`). For the 24 constructs whose word becomes a different token at module level than indented (`for` against `▁for`; 12 of them pass the gate), an indented profile (function and method pooled) is added. These are extra arrays (`concept_module`, `concept_indented`, …). In `v1` the profile every later step read was `concept`, from all 720 prompts pooled over the three scopes; only `atlas.py b4` (one role, two tokens) read the scope profiles. **In version 4 the 12 such constructs in P₁ are read on `concept_indented`** (480 prompts of A and of B), because the read-site gate is passed on the indented prompts and a profile should not pool two tokens. `v4/c18_indented.py` rebuilds their carrier sets at all 61 references from the stored `concept_indented`, and `v4/c18_merge.py` writes the released index with them replaced (`validation/paper1_v4/carriers_v4/`; `validation/carriers/` keeps `v1`'s, which the second paper reads). The 720-prompt profiles stay stored.
6. **Twin 2** is stored as its concept profile only; the numbers later steps need from twin 2 go into `TWINS.json`.

**Input**
- Step 4's `record/<ref>/`: the accumulators of A, B and C, and the scope accumulators.
- `validation/battery/SCOPE_SCHEDULE.json` and `inventory/inventory_v2.json` (for the names).

**Code: `profilebattery/profiles/`**

| file | what it does |
|---|---|
| `cells.py` | the 20 yardstick cells: 5 position bands × 4 token classes |
| `yardstick.py` | μ₀ and σ₀ per reference, layer and cell from set C; the smooth floor and its ε |
| `profile.py` | standardises each prompt in its cell; the mean, standard error, median and core bootstrap |
| `scoped.py` | profiles restricted to scopes, from the scope accumulators |
| `layers.py` | the verdict layer of a construct: its home layer from earlier work if in 1–22, else layer 12 |
| `names.py` | one name per construct on the reading side (`dict` against `dict__builtin`) |
| `resolve.py` | the one way later steps read a profile: from the dataset only; it stops if a local copy is found |

**Scripts**

| script | what it does |
|---|---|
| `compute_profiles.py` | all profiles of one reference, both twins → `profiles/<ref>/` |
| `run_s15.py` | runs `compute_profiles.py` over all 61 references, uploading each and resuming from what is uploaded |

**The flow**

```
run_s15.py  for each of the 61 references:
  compute_profiles.py
    record/remote.py          fetch record/<ref>/ (C cells, A and B per construct)
    yardstick.py → cells.py   μ₀, σ₀ from twin's C
    profile.py                π(A), π(B), SE, median, core bootstrap; concept = π(A) − π(B)
    scoped.py                 the scope-restricted profiles (SCOPE_SCHEDULE.json)
                                                      → profiles/<ref>/twin1/<c>.npz,
                                                        twin 2's concept, TWINS.json, SUMMARY.json
```

**Output**

| file (dataset) | what it holds |
|---|---|
| `profiles/<ref>/twin1/<construct>.npz` | the concept profile and, for A and B: profile, SE, median, raw mean, bootstrap and core means; the scope profiles |
| `profiles/<ref>/twin2/…`, `TWINS.json`, `SUMMARY.json` | twin 2's concept profile; the twin scalars; a summary per reference |

**In the dataset** (`v4/r8_release_profiles.py`): for the 169 constructs that are read, at all 61 references, `profiles/<ref>/twin1/<construct>.npz` holds `concept`, `concept_se`, `A_mean`, `A_raw` and `B_raw`, and `profiles/<ref>/twin2/<construct>.npz` holds `concept` and `concept_se`. For the twelve constructs read on indented prompts, twin 1 also holds `concept_indented` and `concept_se_indented`, and twin 2 `concept_indented`. The arrays are copied as stored. Three things to know:

- The five built-in names `dict`, `list`, `set`, `slice` and `tuple` are in `<name>__builtin.npz`, as in the record.
- `profiles/pretrain_iter_0484865/twin1/For.npz` is the full file of `v1`, the worked example. It holds every array, with the means per core and per scope.
- The files do not hold raw means on the indented prompts, nor an uncertainty or raw means for twin 2: the full files have none. The means per core and per scope, and the stored resampling, are not released; they follow from the record.

The twin unit of every construct at every reference, computed from these files, is `validation/paper1_v4/release/TWIN_UNITS_v4.csv` (`v4/r8_twin_units.py`).

**Things to know**
- **A profile measures distinguishability from ordinary code, not activation strength.** σ₀ changes over training: the median σ₀ of set C falls from 0.48 at `pretrain_iter_0001000` to 0.33 at `0020000` and 0.18 at `0484865` (0.50, 0.36, 0.18 at layer 12; untrained 0.50). So a profile's standardised size can rise while its raw size falls (for `for`: raw 184 → 96, standardised 240 → 252). The raw means are kept so that both readings can be made.
- **ε is a declared choice.** Check 8 measures how much it moves the profile.
- **For checks that need it, the indented profile is rebuilt from the per-scope accumulators** (`profiles/scoped.py`), set B restricted the same way. The stored `concept_indented` and this route agree.

**Paper:** §4.2, §4.3, A.6.

### Step 6 — Validation: check them

**What the step is for.** It decides which profiles can be read. It names each construct's carrier set, measures how well the instrument agrees with itself (the twin ceiling), and runs the eight checks of the licence on every construct.

**What is done**
1. **Name the carrier sets** (`build_carriers.py`). For every reference, twin and construct, the carrier set is the 5% of neurons with the largest squared entries of the concept profile, that is the largest in absolute value, of either sign: 7,373 of the 147,456 neurons. A second set is kept within the construct's verdict layer alone (307 neurons). These sets are the input of every later reading.
2. **Run the suite** (`run_validation.py`). For one reference it runs the checks in `checks.py`, with every sensitivity in twin units, and writes `SUITE.json`. Checks that cannot run say so by name.
3. **Assemble the licence** (`atlas.py b1`). One row per construct, 188, from the suite at the final checkpoint and check 9's pairs of adjacent checkpoints.
4. **Re-run on single prompts** (`recheck_per_prompt.py`). Checks 2, 3, 7a and 7b need activations on single prompts; they are re-run for the 31 constructs that have them. `licence_table.py` folds the results into the licence.
5. **Compute what the suite left out.**
   - `twin_ceilings.py`: the overlap of the twins' carrier sets, for every construct at every reference.
   - `check4_relative.py`: check 4 in twin units, on the same distance as the other checks.
   - `check6_companions.py`: the companion asymmetry between A and B, on the stored battery.
   - `check6_reweight.py` and `check6_turnover.py`: B re-weighted to A's companion shares, and what that changes (B.3).
   - `band_held.py`: the length index with the position band held fixed.
6. **Write the tables** (`licence_tables.py`): `v1`'s Tables B.1–B.3 (`v1`'s numbering), the gate's shares and the null ratios.

**On the profile (version 4).** `run_validation.py` and `checks.py` compute checks 1–5 and 8 on π(A), with π(A)'s twin distance as the unit, and the nulls with 8 draws (its `n_rep=8` overrides the default 20). For Paper 1 version 4 they are recomputed on the profile π(A) − π(B), set B whole, the twelve on 480 prompts, the twin unit on the profile and over all 24 layers:

| script (`experiments/v4/`) | what it recomputes | output (`validation/paper1_v4/`) |
|---|---|---|
| `c5_checks_on_profile.py` | checks 1, 5 and 8, the twin unit in both forms; set B re-weighted to A's cells; §6.3's sets with set B free of the second role | `c5/` |
| `c6_checks_per_prompt.py` | checks 2 and 3, 31 constructs, from single-prompt arrays; check 2 also against the held-out rest | `c6/` |
| `c7_check4.py` | check 4 with the corrected alternative set A, at layer 12 and over all layers | `c7/` |
| `c22_check6_indented.py` | check 6 (Table B.2) with the twelve on 480 prompts; with `--all-p1`, over all 169 | `c22/`, `c22/all_p1/` (all 169) |
| `c24_nulls_reweight.py` | checks 7a and 7b with 100 draws (7b also on the profile), the ratio at layer 12 and the smallest over layers; check 6's re-weighting over all layers | `c24/` |
| `c29_check6_turnover.py` | check 6's turnover on the 480 indented prompts, for `For` and `With`: the carrier sets before and after re-weighting set B, with the twins' ceilings, at the four references with single-prompt arrays (B.3, F.1) | `c29/` |
| `c4_resolution.py` | the resolution: the step between adjacent checkpoints in the twin unit of the same object and layers | `c4/` |
| `r4_tables_v4.py` | **the values behind Appendix B**: every construct (188 rows: the gate and checks 1, 4, 5, 8, set B re-weighted to A's cells, the twin unit, the ceiling), the constructs with single-prompt arrays (31 rows: checks 2, 3, 7a, 7b), the twin ceilings of every construct at all 61 references from the version-4 carrier index, and a control file with each median against the value the paper prints | `release/CHECKS_ALL_CONSTRUCTS_v4.csv`, `CHECKS_PER_PROMPT_v4.csv`, `TWIN_CEILINGS_v4.json`, `R4_CONTROLS.json` |

Table B.1 is read from the two files above, Table B.2 is `c22/` and Table B.3 is `c20/TABLE_B3_BY_KIND_v4.json` (step 7; the tables were renumbered in draft 0.80, and the file names carry no number where a number could mislead). `APPENDIX_B1_checks.md` of `v1` has no writer and no version-4 successor: its content is in the two files above. `validation/paper1_v4/release/MANIFEST_PAPER1_v4.md` (also at the top of the dataset) gives the file and script of every figure and table.

**The checks** (`checks.py`). The paper's eight checks are 1 to 8; check 7 has two nulls, 7a and 7b. The suite numbers them differently: its 7 is the two nulls, its 8 is the paper's 8, and its 9 (adjacent checkpoints) is not a check in the paper but the resolution (§5.3). The table uses the suite's numbering, with the paper's in brackets.

| check | what it compares |
|---|---|
| 1 twins | twin 1 against twin 2: the noise floor, and the unit of every other check |
| 2 convergence | a profile from fewer prompts against the full one |
| 3 length | the profile at padding 0, 1 and 2 |
| 4 second filling (paper: the alternative set A) | the profile with the alternative set A in place of set A, against the base |
| 5 calibration | whether the stated errors cover the twins' differences |
| 6 companions | the A-against-B companion asymmetry |
| 7 nulls (paper 7a, 7b) | the profile's size against scrambled and split-half nulls |
| 8 ε | the profile at other floors |
| 9 adjacent (paper: the resolution) | the step between adjacent checkpoints |

**Input**
- Step 5's profiles (through `resolve.py`), for the carrier sets and the suite.
- Step 4's record: accumulators for checks 4 and 6, single-prompt arrays for the re-runs.
- Step 3's battery and `probe/companions.json`, for check 6.

**Code: `profilebattery/validation/`**

| file | what it does |
|---|---|
| `checks.py` | the checks, each returning one row of the licence |
| `metrics.py` | cosine, the cosine corrected for noise (disattenuated), relative distance, twin units, the pure-noise level |
| `watched.py` | three smoke-test numbers for the sweep; never computed (step 4) |

**Scripts**

| script | what it does |
|---|---|
| `build_carriers.py` | the carrier sets of all 61 references → `validation/carriers/` |
| `run_validation.py` | the suite for one reference → `validation/<ref>/SUITE.json` |
| `atlas.py b1` | the licence → `LICENCE_TABLE.{json,csv}` |
| `recheck_per_prompt.py` | checks 2, 3, 7a, 7b on single prompts → `RECHECK_PER_PROMPT.json` |
| `licence_table.py` | the licence with the re-runs folded in → `LICENCE_TABLE_CORRECTED.json` |
| `twin_ceilings.py` | → `TWIN_CEILINGS.json` |
| `check4_relative.py` | → `CHECK4_RELATIVE.{csv,json}` |
| `check6_companions.py` | → `CHECK6_COMPANIONS.{csv,json}` |
| `check6_reweight.py` | → `CHECK6_REWEIGHT.json` |
| `check6_turnover.py` | → `CHECK6_TURNOVER.json` |
| `band_held.py` | → `LENGTH_BAND_HELD.json` |
| `licence_tables.py` | → `TABLE_B1`–`TABLE_B3`, `GATE_SHARES.json`, `NULL_RATIOS.json` |

**The flow**

```
1  build_carriers.py       profiles/, all 61 references          → validation/carriers/
2  run_validation.py       profiles/, record/, per reference     → validation/<ref>/SUITE.json
3  atlas.py b1             SUITE.json (final), s1_check9 SUITEs  → LICENCE_TABLE.json
4  recheck_per_prompt.py   record/ single prompts, phase_battery/ → RECHECK_PER_PROMPT.json
   licence_table.py        LICENCE_TABLE.json + the re-runs      → LICENCE_TABLE_CORRECTED.json
5  twin_ceilings.py        validation/carriers/                  → TWIN_CEILINGS.json
   check4_relative.py      LICENCE_TABLE.json, record/ (A, alt)  → CHECK4_RELATIVE
   check6_companions.py    phase_battery/, probe/companions.json → CHECK6_COMPANIONS
   check6_reweight.py      record/ single prompts                → CHECK6_REWEIGHT.json
   check6_turnover.py      check6_reweight's weights, record/    → CHECK6_TURNOVER.json
   band_held.py            record/, phase_battery/               → LENGTH_BAND_HELD.json
6  licence_tables.py       all of the above, SPLIT.json          → TABLE_B1–B3
```

**Output**, in the dataset:

| file | what it holds |
|---|---|
| `validation/carriers/<ref>.{npz,json}` | `v1`'s carrier sets of every construct and twin, 61 references, and `VERIFY.json`. Version 4's, with the twelve on 480 prompts, are `validation/paper1_v4/carriers_v4/<ref>.npz` (step 5) |
| `validation/<ref>/SUITE.json` | the suite's output per reference |
| `validation/paper1/LICENCE_TABLE.{json,csv}`, `LICENCE_TABLE_CORRECTED.json` | the licence, before and after the re-runs |
| `validation/paper1/TWIN_CEILINGS.json` | the twin ceiling of every construct at every reference |
| `validation/paper1/CHECK4_RELATIVE.*`, `CHECK6_*`, `LENGTH_BAND_HELD.json`, `RECHECK_PER_PROMPT.json` | the extra checks |
| `validation/paper1/TABLE_B1`–`TABLE_B3`, `GATE_SHARES.json`, `NULL_RATIOS.json` | Appendix B |

**Things to know**
- **The suites `atlas.py b1` reads** — `validation/pretrain_iter_0484865/SUITE.json` and the five `validation/s1_check9/*/SUITE.json` — were not in `v1` of the dataset (which holds `SUITE.json` for `untrained` and the seven references from `0001000` to `0020000`). They are added in version 2, so `atlas.py b1` can be re-run from the release.
- **Table B.1 prints raw cosines** (check 4: the raw cosine at layer 12; check 1: the median over the 24 layers). The corrected cosines are in `LICENCE_TABLE.json`.
- **Check 4's label** is "second filling" in `licence_tables.py` (it said "re-weighting" in `v1`).
- **Twin units in `v1` are π(A)'s.** Every "in twin units" number of `v1`'s tables divides by π(A)'s twin distance, about 2.4 times smaller than the profile's. The version-4 scripts divide by the profile's.

**Paper:** §5.1, §5.2, Appendix B, Appendix F.

### Step 7 — Results: make the paper's results

**What the step is for.** It makes the readings the paper reports: what the instrument shows once a profile is licensed. It has no folder of its own: its scripts read the carrier sets and tables of step 6, the profiles of step 5 and the loss of step 4.

**What is done**, by section of the paper:
1. **The overlap against the number of cores** (§5.4, B.5). `core_curve.py` builds profiles from k = 1, 2, 4, 8 cores of each twin and measures the overlap of their carrier sets. `core_curve_by_kind.py` splits the result by the generator's family and by what stands before the read site.
2. **The readings of §6** (`atlas.py`):
   - `b2`: the data of the figures;
   - `b3`: `for` at the four references with single prompts;
   - `b4`: one role, two tokens (`▁for` indented, `for` at module level);
   - `b5`: two uses of one token, and locating constructs by class;
   - `b6`: whether shared carriers cluster the grammar's families;
   - `b8a`: the prompts' lengths in tokens; `b8b`: the neuron map of `for`.
3. **The removal test** (§6.2, C.1). Zero a construct's carrier set and measure its loss:
   - `construct_token_loss.py` reads the loss at the construct's own word, for all 188;
   - `ablation_pilot.py`, then `ablation_full.py`, run the removal at three references against control masks of the same size;
   - `ablation_stable.py`, `ablation_nats.py` and `ablation_ranks.py` express the effect in the control's units, in nats and as a rank among the controls;
   - `ablation_splits.py` repeats it with carrier sets from three yardstick splits.
4. **The yardstick** (§6.4, C.6).
   - `b10.py`: does a coarser yardstick change the carrier sets?
   - `b10v.py`: the code-structural yardstick and its removal comparison;
   - `b10_fit.py`: the turnover curve with the spacing of checkpoints taken into account;
   - `c3_yardstick_nats.py`: the yardstick comparison in nats;
   - `pooled_sets_169.py`: the clustering on carrier sets from one pooled cell.
5. **The probe** (§6.4, C.5). `b9_b10.py` trains linear probes on the residual stream at the four references with single prompts; `probe_margins.py` reports accuracy against the probe's margin.
6. **The figures.** `figure1.py` lays out the 147,456 neurons and draws the neuron map; `figure1_small.py` uses that layout for Figure 1 (`for`'s carriers in place) and `figure_c1.py` for Figure C.1, the full map.

**Input**
- Step 6: `validation/carriers/`, `LICENCE_TABLE.json`, `TWIN_CEILINGS.json`, `SPLIT.json`.
- Step 5: the profiles, through `resolve.py`.
- Step 4: the record (single prompts for the probe and `b10v.py`; accumulators for `core_curve.py`) and the loss.
- The model itself, for the removal test only: `ablation_pilot.py` and `ablation_full.py` run it with carriers zeroed.

**Code.** No folder. The scripts use `profiles/` (step 5), `record/sweep.py` (step 4, for the removal) and `generate/positions.py` (step 3, the loss positions). Most import helpers from `atlas.py`.

**Scripts**

| script | what it does | output (`validation/…`) |
|---|---|---|
| `core_curve.py` | overlap against the number of cores | `paper1/core_curve/CORE_CURVE.{csv,json}` |
| `core_curve_by_kind.py` | the same by family, and the form before the read site | `paper1/core_curve/CORE_CURVE_BY_KIND.{csv,json}` |
| `atlas.py b2`–`b6`, `b8a`, `b8b` | the readings of §6 | `paper1/FIGURES.json`, `FOR_EXAMPLE.json`, `TWO_USE_SHARING.json`, `LOCATE_BY_CLASS.json`, `FAMILIES.json`, `LENGTHS.json`, `MAP_For.json`, `SCOPE_OVERLAP.json` |
| `construct_token_loss.py` | the loss at the construct's word | `loss_offset0/CONSTRUCT_TOKEN_LOSS.json` |
| `ablation_pilot.py` | the removal test, first pass | `carriers/VERDICT_LAYERS.json` |
| `ablation_full.py` | the removal test at three references | `ablation/FULL_<ref>.json`, `PLAN.json` |
| `ablation_stable.py`, `ablation_nats.py`, `ablation_ranks.py` | the removal effect in three units | `paper2/ABLATION_{STABLE,NATS,RANKS}.json`, `TABLE_D1_ablation` |
| `ablation_splits.py` | the removal with three yardstick splits | `paper1/ABLATION_SPLIT_MASKS.json`, `ablation_splits/` |
| `b10.py` | the coarse yardstick | `paper1/YARDSTICK_coarse.json`, `TURNOVER_CLASSES_ONLY.json`, `b10/` |
| `b10v.py` | the code-structural yardstick | `paper1/YARDSTICK_v_routes.json`, `b10v/` |
| `b10_fit.py` | the spacing-adjusted turnover | `paper2/B10_SPACING_ADJUSTED.json` |
| `c3_yardstick_nats.py` | the yardsticks in nats, as in `v1` (version 4: `v4/c28_table_c1.py`) | `paper1/C3_YARDSTICK_NATS.json`, `TABLE_C3_yardsticks` |
| `pooled_sets_169.py` | clustering on one-cell carrier sets | `paper1/POOLED_SETS_45.json` |
| `b9_b10.py` | the probes, and B10's single-prompt half | `paper1/PROBE.json`, `PROBE_TWO_ROLE.json`, `YARDSTICK_iv_cells.json`, `b9b10/` |
| `probe_margins.py` | accuracy against margin | `paper1/PROBE_MARGINS.json`, `TABLE_probe_margins` |
| `figure1.py`, `figure1_small.py`, `figure_c1.py` | Figures 1 and C.1 as in `v1` (version 4: `v4/c21_figure1_v4.py`) | `paper1/FIG1_neuron_map.json`, `FIG1_carriers_in_place.json`, `FIGC1_neuron_map.json` |

**Version 4's results** (`experiments/v4/`, output in `validation/paper1_v4/`):

| script | what it recomputes | paper |
|---|---|---|
| `c9_categories.py` | the clustering by category: p = (1+k)/(1+n) at 10,000 draws, duplicate labels removed (147 tests), Holm | C.4 |
| `c30_pooled_sets_v4.py`, and `c9_categories.py --carriers paper1_v4/carriers_v4 --pooled paper1_v4/c30/pooled_sets_v4 --tag v4carriers` | C.4 on version 4's carrier sets: the one-cell sets of the 169 with the twelve on 480 prompts (five built with `c28_pooled_sets.py --constructs …`), then the clustering on both | C.4 |
| `c10_degree_noself.py` | a neuron's degree over the **other** 168 sets | Figure 1, C.7 |
| `c11_concentrated.py` | "concentrated" and P₂, re-derived (its input had no writer) | A.6; the second paper |
| `c12_probe_numbers.py` | the probe numbers at the verdict layer | C.5 |
| `c14_cells.py`, `c15_confirm.py`, `c15_shared_cores.py`, `c17_setb.py` | facts about the cells, shared cores, storage and set B | A, D |
| `c20_table2_for.py` | the overlap by number of cores for the twelve on 480 prompts, and `for` at four references (Table C.4); reads `core_curve.py`'s output for the other 157 | §5.4, B.5, C.2 |
| `c20b_table_b3_by_kind.py` | Table B.3: the overlap by number of cores by kind of construct, from `c20`'s rows for the twelve and `core_curve_by_kind.py`'s for the rest | §5.4, B.5 |
| `c21_figure1_v4.py` | Figures 1 and C.1 from `carriers_v4`, degree over the other 168 | Figure 1, C.1 |
| `ablation_full.py --constructs For If Import ImportFrom Try While With --indented For,If,Import,ImportFrom,Try,While,With --carriers <index> --n-random 200` | the removal test for the seven of its 16 constructs among the twelve, on a GPU. With `--carriers validation/paper1_v4/carriers_v4` (the result, `paper1_v4/c23/`); with `v1`'s `validation/carriers` (the same prompts with `v1`'s sets, `paper1_v4/c23b/`); with `validation/paper1_v4/carriers_v4_one` (the sets from one pooled cell, `paper1_v4/c28/`) | §6.2, C.1 |
| `c5b_two_role.py` | §6.3's overlaps of one token in two roles (`for` against its five other roles, `if` against `IfExp`), from `c5`'s carrier sets with set B sibling-free and whole | §6.3, C.7 |
| `c23b_compare.py` | the run with the present carrier sets against the run with `v1`'s, on the same prompts: what changes with the carrier sets alone | C.1 (Table C.1) |
| `c27_c1_intervals.py` | intervals for the three medians of the removal test over the 16, the seven replaced (construct bootstrap, 10,000 resamples) | §6.2, C.1 |
| `c28_pooled_sets.py`, `c28_table_c1.py` | the carrier sets from one pooled cell for the seven, and the table of the two yardsticks in nats | C.1 (Table C.2) |
| `c25_coarse_yardsticks.py` | the coarser yardsticks with the twelve on 480 prompts, against `carriers_v4` | §6.4, C.6 |
| `c26_a6_counts.py` | the two counts of A.6 (norm directions; the layer of largest response without the last layer) | A.6 |


**The flow.** Most scripts are independent of one another; these orders matter:

```
ablation_pilot.py → ablation_full.py → ablation_stable.py → ablation_nats.py, ablation_ranks.py
b9_b10.py, b10.py, b10v.py → ablation_splits.py → c3_yardstick_nats.py
b9_b10.py → probe_margins.py
core_curve.py → core_curve_by_kind.py
figure1.py → figure1_small.py, figure_c1.py
```

**Things to know**
- **Some of Paper 1's numbers are in `validation/paper2/`**: the removal effect (`ABLATION_*.json`) and `B10_SPACING_ADJUSTED.json`. The folder name is historical.
- **The core curve** (`validation/paper1/core_curve/`: `CORE_CURVE.*`, `CORE_CURVE_BY_KIND.*`, `per_construct/`) was not in `v1` of the dataset; it is added in version 2, because `v4/c20_table2_for.py` and `v4/c20b_table_b3_by_kind.py` read it for Table B.3.
- **`ablation_nats.py`, `ablation_ranks.py` and `b10_fit.py` import `relatedness.py`**, a script of the second paper included here for them.

**Paper:** §5.4, §6, Appendix C, B.5.

## Release: the dataset

**Version 1** (`v1`, 6 Nov): `record_size.py` measures the record's size, `irreplaceable.py` lists what cannot be rebuilt, and `build_provenance.py` assembles `PROVENANCE.md`. Output: `validation/paper1/RECORD_SIZE.json`, `IRREPLACEABLE.json`, `PROVENANCE.md`. They describe the freeze of October and are kept unchanged as its history; two of their statements are out of date (that the battery cannot be regenerated, and that the twins share their cores).

**Version 2** adds files to the dataset and changes none of `v1`'s, because the second paper's manifest reads `v1`'s files (among them `validation/carriers/`, whose carrier sets are `v1`'s). What it adds (855 files, 329 MB, including the dataset card):

| path in the dataset | what it is |
|---|---|
| `validation/paper1_v4/` | every version-4 output of steps 5–7 (`c4/` to `c30/`), the version-4 carrier index (`carriers_v4/<ref>.npz`, 61 references, with the twelve on 480 prompts), the one-cell sets of the removal test (`carriers_v4_one/`), the tables of `r4_tables_v4.py` (`release/`), the battery checks (`r5/`), and Figure A.2 as redrawn (`figures/`). Included since 10 Dec: the stored means of the alternative set A at the final checkpoint (`c7/record/`, 2.5 GB), from which `v4/c7_check4.py` computes check 4. Not included: logs |
| `phase_battery_v4/` | the corrected alternative set A, redacted, with its hashes as recorded and as released |
| `validation/pretrain_iter_0484865/SUITE.json`, `validation/s1_check9/*/SUITE.json` | the six suites `atlas.py b1` reads |
| `validation/paper1/core_curve/` | the core curve, which `c20_table2_for.py` reads |
| `MANIFEST_PAPER1_v4.md` | the file and script of every figure and table of Paper 1 version 4, as the paper's Table D.1 |
| `PROVENANCE_v2.md` | every added file with its size and sha256, and the battery checks (`v4/r5_provenance_v2.py`) |
| `REDACTION_v2.json` | the files in which a local path was replaced by `<data>`, as in `v1` |

The scripts: `v4/r5_battery_hashes.py` (the recorded battery is `570b42db…`; the released one differs from it only in the redacted sets; the local copy equals the published tag file by file), `v4/r5_rebuild_check.py` (a rebuild against the stored hashes) and `v4/r5_provenance_v2.py`.

---

## Install and run

```sh
pip install -e .                      # add [figures] for the plots, [dev] for the tests
export ATLAS_DATA=./AtlasOpenCoder    # unset, it falls back to ./AtlasOpenCoder
python -m experiments.<name>          # from the repository root; or PYTHONPATH=. python experiments/<name>.py
```

- **Python 3.12** (3.12.13 rebuilds the battery exactly), and **`black` 26.5.1** for anything
  that generates prompts. `pyproject.toml` asks for `black>=24.0`; for a rebuild, install the
  exact version.
- Every module finds the dataset through `profilebattery.paths.data_root()`; nothing hardcodes a
  path. Scripts that fetch record files keep them in `$PB_SCRATCH` (default: the system's
  temporary folder) and delete them after use.
- The dataset's `REBUILD.md` says which scripts of `v1` run from the dataset alone.

## Tests

```sh
ATLAS_DATA=./AtlasOpenCoder pytest tests
```

23 modules: 427 tests pass and 2 are skipped against the dataset. Set `ATLAS_DATA` first: the
tests that read the calibration tables fail without it.

## Licence

Apache-2.0 for this code. The **dataset** is CC BY 4.0 for its own content, but its padding
snippets are third-party and keep their original licences: see `AtlasOpenCoder/ATTRIBUTION.md`.

## Citing

Cite the paper, and name the tag of the dataset and of this repository with any number you take
from them. `CITATION.cff` gives the entry.
