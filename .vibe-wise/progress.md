# Learning Progress

## Pending decision
Decision: Symmetric GCNConv-style layer with VAE edge weights in every model (learner's proposal, 2026-12-08; learning/symmetric-vae-layer.md).
Stage: Build checkpoint — awaiting learner's e_{u,v} formula (which VAE quantity, symmetric?, what d_hat becomes) and a VAE-keeping control (e.g. idea of removing embedding information). AI gave concepts + PyG API + plumbing only; learner/Laurin write function, model, wiring. Then AI reviews code and runs on nitro.
Earlier, still unanswered:
- What should the VAE add (use of sigma^2, a likelihood for 0/1 or TF-IDF features, collapse detection)? Asked 2026-12-07.
- Variational extension (#8, design note merged via PR #9): binary vs continuous a_vu, and how it enters aggregation. Asked 2026-12-07.
- Protocol: README plan vs what was run (#2).
Evidence the learner has (2026-12-07 runs, Laurin's code, run by AI on nitro): on Cora, WikiCS, PubMed the eps=1 control (uniform weights, same layer) matches eps=0.1 within 0.4/0.2/1.2 pp; the gain over GCNConv comes with uniform weights. Injected edges get higher mean weight (seed 1, 40%). VAE KL small on all three.

## Superseded: autoencoder design (2026-12-04)
The 4-part split (#2-#5) was approved but Laurin's code already implements a VAE pipeline; the issues now carry review findings rather than build tasks.

## Final presentation (2026-12-05 → 2026-12-08)
- Syllabus: final presentation Dec 7/9, 5% of grade; AI must not generate final output. AI-made skeleton now has [run] figures/tables for Cora, WikiCS, PubMed incl. eps=1 control; all takeaway/conclusion TODOs still for the team to write.
