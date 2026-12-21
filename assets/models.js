// The shape of every model this page computes a ceiling for or records a
// reading of. Facts about MODELS, kept apart from data/compendium.json, which
// holds facts about hardware and what it was seen to do.
//
// Transcribed on 2026-10-14 from each model's published config.json (`source`,
// pinned to the repo commit in `revision`) and its model card or checkpoint
// headers (`params.source`), not recalled. Layer types are counted from the
// config's own layer_types list (or its explicit pattern fields), so a model
// that breaks the pattern cannot slip through as "every fourth layer".
//
//   params.total     every weight the main decode pass keeps in GPU memory:
//                    excluding vision towers, MTP heads and lookup tables, which
//                    are counted apart (below)
//   params.active    weights read per decoded token (all of them, for dense)
//   params.counted   for an MoE model, where total and active were summed: the
//                    safetensors headers, whose active (everything outside the
//                    routed experts plus the router's share of them) is what a
//                    token reads. Model-card figures are rounded, and some
//                    leave out embeddings or other weights a token does read;
//                    the card's figures are given beside it
//   params.mtp       the checkpoint's multi-token-prediction head, summed from
//                    its safetensors headers (0: the checkpoint carries none).
//                    Resident only when speculative decoding uses it
//   params.lookup, params.lookupBits
//                    n-gram / Engram-style tables read by lookup, a few rows per
//                    token: a capacity cost, placed in host RAM, not bandwidth
//   params.split     where mtp and lookup were counted
//   lookupReads      how a token reads its lookup tables: `tables` lists, per
//                    table, the layer that reads it (1-based, as configs number
//                    them) and the rows it gathers per token; `rowValues` is a
//                    row's width. The row addresses depend on the token ids
//                    alone, so a token's rows can be requested as soon as the
//                    token is sampled, and the layers before the reading layer
//                    are the time a read has to land unnoticed
//   params.inputEmbedding, params.tiedEmbeddings
//                    vocab x hidden from the same config. A decode step reads one
//                    row of an untied input embedding, so ceilings take it out of
//                    the bytes and FLOPs per token; a tied one is read in full as
//                    the output head, so it stays in
//   moe              experts per MoE layer, how many the router picks per
//                    token, and shared experts (always run). `layers` is how
//                    many layers hold routed experts and `routed` their weights,
//                    summed from the safetensors headers (`split`): what an
//                    engine can move to host RAM for the CPU to compute. A
//                    token reads expertsPerToken / experts of each layer's
//                    routed weights. `sharedParams` is the shared experts'
//                    weights from the same headers: they stay on the GPU and
//                    can run while the CPU works on the routed ones
//   layerTypes       full_attention / sliding_attention / linear_attention /
//                    ffn_only -- how many of each; they sum to `layers`
//   heads, kvHeads, headDim
//                    attention shape; `attention.full` / `.sliding` override
//                    it per layer type where a model uses two shapes
//   mla              multi-head latent attention: one compressed latent per
//                    position instead of per-head keys and values
//   sparse.budget    positions a block-sparse "full" layer reads per step
//   sparse.index     its indexer, which scores every position to choose them:
//                    `heads` query heads over `keyHeads` keys of `headDim`,
//                    one key kept per `pool` positions. The keys are cached
//                    and scanned in full every step, so they count toward the
//                    cache and the bytes a step reads
//   linear           recurrent-state shape of the linear-attention layers
//   loop             a span of layers a token runs through more than once with
//                    the same weights (Inkling 2 Mini): `start` and `end` as
//                    the config gives them (0-based, end exclusive), `passes`,
//                    the span's own layer types and MoE layers, and `active`,
//                    the weights one pass through it reads (from the headers).
//                    Each pass keeps its own cache, so the cache, the attention
//                    work and the weights read count every pass; the weights
//                    are stored once
//
// assets/ceiling.js turns these into bytes and FLOPs; tools/test-kv.mjs holds
// the cache arithmetic against what first-party lines actually measured.

export const MODELS = {
  qwen38_27b: {
    label: "Qwen3.8-27B",
    repo: "Qwen/Qwen3.8-27B",
    source: "https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/config.json",
    revision: "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    params: {
      total: 26895998464,
      active: 26895998464,
      source: "https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/README.md",
      quote: "- Number of Parameters: 27B",
      inputEmbedding: 1271398400,
      tiedEmbeddings: false,
      mtp: 424699392,
      split: "safetensors headers of Qwen/Qwen3.8-27B at 1d4bf0f2ff60: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 64,
    layerTypes: {
      full_attention: 16,
      linear_attention: 48
    },
    heads: 24,
    kvHeads: 4,
    headDim: 256,
    linear: {
      kind: "gated-deltanet",
      valueHeads: 48,
      keyHeads: 16,
      keyHeadDim: 128,
      valueHeadDim: 128
    },
    maxPositions: 262144,
    note: "Dense in weights but hybrid in attention: 48 Gated DeltaNet layers to 16 full-attention ones. The count excludes the vision tower and the 0.42B MTP head (params.mtp)."
  },
  qwen38_flash_next: {
    label: "Qwen3.8-Flash-Next",
    repo: "Qwen/Qwen3.8-Flash-Next",
    source: "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/config.json",
    revision: "de4b8e4d43b917e7706784d8bb445c9af86a3540",
    params: {
      total: 125743653763,
      active: 7306994563,
      source: "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/README.md",
      quote: "- Number of Parameters: 125B with 6B activated, plus 51B n-gram embedding and 4B MTP",
      counted: "safetensors headers of Qwen/Qwen3.8-Flash-Next at de4b8e4d43b9: total sums the decode pass's tensors, MTP layers, vision tower and lookup tables left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives 125B total and 6B active",
      inputEmbedding: 635699200,
      tiedEmbeddings: false,
      mtp: 2607150848,
      lookup: 51200245792,
      lookupBits: 16,
      split: "safetensors headers of Qwen/Qwen3.8-Flash-Next at de4b8e4d43b9: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    lookupReads: {
      tables: [{ layer: 2, rows: 16 }],
      rowValues: 160,
      source: "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/de4b8e4d43b9/config.json",
      quote: "\"heads_per_ngram\": 8, \"ngram_size\": 3, \"ple_embed_dim\": 2560, \"ple_layer_ids\": [2]",
      note: "Rows per token are (ngram_size - 1) x heads_per_ngram = 16, each 2560 / 16 = 160 values of one shared table; the checkpoint's shards are [2500012, 160] with 16 head offsets, which agrees. Qwen's README: \"the embedding table can be offloaded to host memory and overlapped with model computation through asynchronous prefetching\"; its tech report: \"We place it at Layer 2, allowing host-memory prefetching to overlap with the computation of the first layer.\""
    },
    layers: 48,
    layerTypes: {
      full_attention: 12,
      linear_attention: 36
    },
    heads: 24,
    kvHeads: 2,
    headDim: 256,
    sparse: {
      budget: 2048,
      index: {
        heads: 4,
        keyHeads: 1,
        headDim: 128,
        pool: 4,
        quote: "\"indexer_budget\": 2048, \"indexer_compress_ratio\": 4, \"indexer_head_dim\": 128, \"indexer_kv_heads\": 1, \"indexer_n_heads\": 4"
      }
    },
    linear: {
      kind: "gated-deltanet",
      valueHeads: 48,
      keyHeads: 16,
      keyHeadDim: 128,
      valueHeadDim: 128
    },
    moe: {
      experts: 512,
      expertsPerToken: 10,
      shared: 1,
      layers: 48,
      routed: 120795955200,
      sharedParams: 236052480,
      split: "safetensors headers of Qwen/Qwen3.8-Flash-Next at de4b8e4d43b9: tensors under .experts. in the decoder layers; shared experts counted apart (sharedParams); quantization scales left out"
    },
    maxPositions: 262144,
    note: "The 12 layers the config calls full attention are block-sparse (Qwen Sparse Attention): an indexer picks at most 2,048 positions per step, so decode reads that many while the cache still holds every position. The indexer's own keys, one 128-value key per 4 positions (indexer_compress_ratio 4), are scanned across every position each step and counted at the narrower of the cache's width and 4.25 bits (1Cat-vLLM's FP4 index rows, 68 B a key). The count excludes the n-gram embedding (51.2B in BF16, params.lookup), which the program that measures this model keeps in host RAM, and the MTP head. The card's \"4B MTP\" is more than the 2.61B of mtp.* tensors in the checkpoint, an MoE layer with all 512 experts; this page guesses the card also counts the input embedding and output head the head shares (2 x 0.64B), which would make 3.88B. Two KV heads: a 4-way tensor-parallel split must replicate them."
  },
  qwen4_35b_a3b: {
    label: "Qwen4-35B-A3B",
    repo: "Qwen/Qwen4-35B-A3B",
    source: "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json",
    revision: "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    params: {
      total: 35037607040,
      active: 3831985280,
      source: "https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md",
      quote: "- Number of Parameters: 35B with 3B activated, plus 20B n-gram embedding and 2B MTP",
      counted: "safetensors headers of Qwen/Qwen4-35B-A3B at c93e56b88723: total sums the decode pass's tensors, MTP layer, vision tower and lookup tables left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives 35B total and 3B activated",
      inputEmbedding: 508559360,
      tiedEmbeddings: false,
      mtp: 858624768,
      lookup: 20480458752,
      lookupBits: 16,
      split: "safetensors headers of Qwen/Qwen4-35B-A3B at c93e56b88723: tensors under mtp.* and the 128 n-gram table shards, summed shape by shape"
    },
    lookupReads: {
      tables: [{ layer: 2, rows: 16 }],
      rowValues: 128,
      source: "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json",
      quote: "\"heads_per_ngram\": 8, \"ngram_size\": 3, \"ple_embed_dim\": 2048, \"ple_layer_ids\": [2], \"split_ngram_parts\": 128",
      note: "Rows per token are (ngram_size - 1) x heads_per_ngram = 16, each 2048 / 16 = 128 values; the checkpoint holds the table as 128 shards of [1250028, 128] with 16 head offsets, which agrees. The card: \"N-gram Embedding: 10,000,000 (bigrams/trigrams at layer 2)\"."
    },
    layers: 40,
    layerTypes: {
      full_attention: 10,
      linear_attention: 30
    },
    heads: 16,
    kvHeads: 2,
    headDim: 256,
    sparse: {
      budget: 2048,
      index: {
        heads: 4,
        keyHeads: 1,
        headDim: 128,
        pool: 4,
        quote: "\"indexer_budget\": 2048, \"indexer_compress_ratio\": 4, \"indexer_head_dim\": 128, \"indexer_kv_heads\": 1, \"indexer_n_heads\": 4"
      }
    },
    linear: {
      kind: "gated-deltanet",
      valueHeads: 32,
      keyHeads: 16,
      keyHeadDim: 128,
      valueHeadDim: 128
    },
    moe: {
      experts: 256,
      expertsPerToken: 8,
      shared: 1,
      layers: 40,
      routed: 32212254720,
      sharedParams: 125911040,
      split: "safetensors headers of Qwen/Qwen4-35B-A3B at c93e56b88723: the fused .mlp.experts. tensors of the 40 decoder layers; shared experts and their gates counted apart (sharedParams)"
    },
    maxPositions: 1048576,
    note: "The card's layout: \"10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))\". The 10 layers the config calls full attention are block-sparse as in Qwen3.8-Flash-Next: an indexer picks at most 2,048 positions per step (\"512 blocks or 2048 tokens\"), so decode reads that many while the cache still holds every position. The indexer's keys, one 128-value key per 4 positions, are scanned across every position each step and counted at the narrower of the cache's width and 4.25 bits (1Cat-vLLM's FP4 index rows). The count excludes the n-gram embedding (20.5B in BF16, params.lookup), the vision tower (0.45B) and the MTP layer: 0.86B of mtp.* tensors against the card's \"2B MTP\", which this page guesses also counts the input embedding and output head the layer shares (2 x 0.51B, 1.88B in all). Four residual branches (hc_count 4, the card's \"Gated Residual\") carry an 8,192-value residual stream; their mixing weights, 0.36B, are in the count. Two KV heads: a 4-way tensor-parallel split must replicate them."
  },
  qwen36_27b: {
    label: "Qwen3.6-27B",
    repo: "Qwen/Qwen3.6-27B",
    source: "https://huggingface.co/Qwen/Qwen3.6-27B/raw/main/config.json",
    revision: "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9",
    params: {
      total: 26895998464,
      active: 26895998464,
      source: "https://huggingface.co/Qwen/Qwen3.6-27B/blob/main/README.md",
      quote: "- Number of Parameters: 27B",
      inputEmbedding: 1271398400,
      tiedEmbeddings: false,
      mtp: 424699392,
      split: "safetensors headers of Qwen/Qwen3.6-27B at 6a9e13bd6fc8: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 64,
    layerTypes: {
      full_attention: 16,
      linear_attention: 48
    },
    heads: 24,
    kvHeads: 4,
    headDim: 256,
    linear: {
      kind: "gated-deltanet",
      valueHeads: 48,
      keyHeads: 16,
      keyHeadDim: 128,
      valueHeadDim: 128
    },
    maxPositions: 262144,
    note: "Dense in weights but hybrid in attention: 48 Gated DeltaNet layers to 16 full-attention ones. Same tensors as Qwen3.8-27B."
  },
  qwen35_27b: {
    label: "Qwen3.5-27B",
    repo: "Qwen/Qwen3.5-27B",
    source: "https://huggingface.co/Qwen/Qwen3.5-27B/raw/main/config.json",
    revision: "fc05daec18b0a78c049392ed2e771dde82bdf654",
    params: {
      total: 26895998464,
      active: 26895998464,
      source: "https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/README.md",
      quote: "- Number of Parameters: 27B",
      inputEmbedding: 1271398400,
      tiedEmbeddings: false,
      mtp: 424699392,
      split: "safetensors headers of Qwen/Qwen3.5-27B at fc05daec18b0: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 64,
    layerTypes: {
      full_attention: 16,
      linear_attention: 48
    },
    heads: 24,
    kvHeads: 4,
    headDim: 256,
    linear: {
      kind: "gated-deltanet",
      valueHeads: 48,
      keyHeads: 16,
      keyHeadDim: 128,
      valueHeadDim: 128
    },
    maxPositions: 262144,
    note: "Dense in weights but hybrid in attention: 48 Gated DeltaNet layers to 16 full-attention ones."
  },
  qwen36_35b_a3b: {
    label: "Qwen3.6-35B-A3B",
    repo: "Qwen/Qwen3.6-35B-A3B",
    source: "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json",
    revision: "995ad96eacd98c81ed38be0c5b274b04031597b0",
    params: {
      total: 34660610688,
      active: 3454988928,
      source: "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/README.md",
      quote: "- Number of Parameters: 35B in total and 3B activated",
      counted: "safetensors headers of Qwen/Qwen3.6-35B-A3B at 995ad96eacd9: total sums the decode pass's tensors, MTP layers, vision tower and lookup tables left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives the same total and 3B active",
      inputEmbedding: 508559360,
      tiedEmbeddings: false,
      mtp: 844640768,
      split: "safetensors headers of Qwen/Qwen3.6-35B-A3B at 995ad96eacd9: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 40,
    layerTypes: {
      full_attention: 10,
      linear_attention: 30
    },
    heads: 16,
    kvHeads: 2,
    headDim: 256,
    linear: {
      kind: "gated-deltanet",
      valueHeads: 32,
      keyHeads: 16,
      keyHeadDim: 128,
      valueHeadDim: 128
    },
    moe: {
      experts: 256,
      expertsPerToken: 8,
      shared: 1,
      layers: 40,
      routed: 32212254720,
      sharedParams: 125911040,
      split: "safetensors headers of Qwen/Qwen3.6-35B-A3B at 995ad96eacd9: tensors under .experts. in the decoder layers; shared experts counted apart (sharedParams); quantization scales left out"
    },
    maxPositions: 262144,
    note: "Hybrid MoE: 30 Gated DeltaNet layers to 10 full-attention ones."
  },
  qwen35_35b_a3b: {
    label: "Qwen3.5-35B-A3B",
    repo: "Qwen/Qwen3.5-35B-A3B",
    source: "https://huggingface.co/Qwen/Qwen3.5-35B-A3B/raw/main/config.json",
    revision: "59d61f3ce65a6d9863b86d2e96597125219dc754",
    params: {
      total: 34660610688,
      active: 3454988928,
      source: "https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/README.md",
      quote: "- Number of Parameters: 35B in total and 3B activated",
      counted: "safetensors headers of Qwen/Qwen3.5-35B-A3B at 59d61f3ce65a: total sums the decode pass's tensors, MTP layers, vision tower and lookup tables left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives the same total and 3B active",
      inputEmbedding: 508559360,
      tiedEmbeddings: false,
      mtp: 844640768,
      split: "safetensors headers of Qwen/Qwen3.5-35B-A3B at 59d61f3ce65a: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 40,
    layerTypes: {
      full_attention: 10,
      linear_attention: 30
    },
    heads: 16,
    kvHeads: 2,
    headDim: 256,
    linear: {
      kind: "gated-deltanet",
      valueHeads: 32,
      keyHeads: 16,
      keyHeadDim: 128,
      valueHeadDim: 128
    },
    moe: {
      experts: 256,
      expertsPerToken: 8,
      shared: 1,
      layers: 40,
      routed: 32212254720,
      sharedParams: 125911040,
      split: "safetensors headers of Qwen/Qwen3.5-35B-A3B at 59d61f3ce65a: tensors under .experts. in the decoder layers; shared experts counted apart (sharedParams); quantization scales left out"
    },
    maxPositions: 262144,
    note: "Hybrid MoE: 30 Gated DeltaNet layers to 10 full-attention ones."
  },
  qwen35_9b: {
    label: "Qwen3.5-9B",
    repo: "Qwen/Qwen3.5-9B",
    source: "https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/config.json",
    revision: "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    params: {
      total: 8953803264,
      active: 8953803264,
      source: "https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/README.md",
      quote: "- Number of Parameters: 9B",
      inputEmbedding: 1017118720,
      tiedEmbeddings: false,
      mtp: 243290624,
      split: "safetensors headers of Qwen/Qwen3.5-9B at c20223623576: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 32,
    layerTypes: {
      full_attention: 8,
      linear_attention: 24
    },
    heads: 16,
    kvHeads: 4,
    headDim: 256,
    linear: {
      kind: "gated-deltanet",
      valueHeads: 32,
      keyHeads: 16,
      keyHeadDim: 128,
      valueHeadDim: 128
    },
    maxPositions: 262144,
    note: "Hybrid: 24 Gated DeltaNet layers to 8 full-attention ones."
  },
  qwen3_next_80b_a3b: {
    label: "Qwen3-Next-80B-A3B-Instruct",
    repo: "Qwen/Qwen3-Next-80B-A3B-Instruct",
    source: "https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json",
    revision: "9c7f2fbe84465e40164a94cc16cd30b6999b0cc7",
    params: {
      total: 79674391296,
      active: 3874929408,
      source: "https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/README.md",
      quote: "- Number of Parameters: 80B in total and 3B activated",
      counted: "safetensors headers of Qwen/Qwen3-Next-80B-A3B-Instruct at 9c7f2fbe8446: total sums the decode pass's tensors, MTP layers, vision tower and lookup tables left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives the same total and 3B active",
      inputEmbedding: 311164928,
      tiedEmbeddings: false,
      mtp: 1650471424,
      split: "safetensors headers of Qwen/Qwen3-Next-80B-A3B-Instruct at 9c7f2fbe8446: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 48,
    layerTypes: {
      full_attention: 12,
      linear_attention: 36
    },
    heads: 16,
    kvHeads: 2,
    headDim: 256,
    linear: {
      kind: "gated-deltanet",
      valueHeads: 32,
      keyHeads: 16,
      keyHeadDim: 128,
      valueHeadDim: 128
    },
    moe: {
      experts: 512,
      expertsPerToken: 10,
      shared: 1,
      layers: 48,
      routed: 77309411328,
      sharedParams: 151093248,
      split: "safetensors headers of Qwen/Qwen3-Next-80B-A3B-Instruct at 9c7f2fbe8446: tensors under .experts. in the decoder layers; shared experts counted apart (sharedParams); quantization scales left out"
    },
    maxPositions: 262144,
    note: "The count excludes the 1.65B MTP head the checkpoint also carries (params.mtp)."
  },
  qwen3_coder_next_80b_a3b: {
    label: "Qwen3-Coder-Next",
    repo: "Qwen/Qwen3-Coder-Next",
    source: "https://huggingface.co/Qwen/Qwen3-Coder-Next/raw/main/config.json",
    revision: "a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb",
    params: {
      total: 79674391296,
      active: 3874929408,
      source: "https://huggingface.co/Qwen/Qwen3-Coder-Next/blob/main/README.md",
      quote: "- Number of Parameters: 80B in total and 3B activated",
      counted: "safetensors headers of Qwen/Qwen3-Coder-Next at a7fbcb5c0e12: total sums the decode pass's tensors, MTP layers, vision tower and lookup tables left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives the same total and 3B active",
      inputEmbedding: 311164928,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of Qwen/Qwen3-Coder-Next at a7fbcb5c0e12: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 48,
    layerTypes: {
      full_attention: 12,
      linear_attention: 36
    },
    heads: 16,
    kvHeads: 2,
    headDim: 256,
    linear: {
      kind: "gated-deltanet",
      valueHeads: 32,
      keyHeads: 16,
      keyHeadDim: 128,
      valueHeadDim: 128
    },
    moe: {
      experts: 512,
      expertsPerToken: 10,
      shared: 1,
      layers: 48,
      routed: 77309411328,
      sharedParams: 151093248,
      split: "safetensors headers of Qwen/Qwen3-Coder-Next at a7fbcb5c0e12: tensors under .experts. in the decoder layers; shared experts counted apart (sharedParams); quantization scales left out"
    },
    maxPositions: 262144,
    note: "Published as Qwen/Qwen3-Coder-Next. Identical tensor names and shapes to Qwen3-Next-80B-A3B; only the RoPE base differs, and it ships no MTP head."
  },
  nemotron3_nano_30b_a3b: {
    label: "Nemotron-3-Nano-30B-A3B",
    repo: "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    source: "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/raw/main/config.json",
    revision: "bf77c3174f68ad409e1c2aa60daeb46e32d1c606",
    params: {
      total: 31577940288,
      active: 3580076352,
      source: "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/README.md",
      quote: "The model has 3.5B active parameters and 30B parameters in total.",
      counted: "safetensors headers of nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 at bf77c3174f68: total sums the decode pass's tensors, MTP layers, vision tower and lookup tables left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives the same total and 3.5B active",
      inputEmbedding: 352321536,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 at bf77c3174f68: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 52,
    layerTypes: {
      full_attention: 6,
      linear_attention: 23,
      ffn_only: 23
    },
    heads: 32,
    kvHeads: 2,
    headDim: 128,
    linear: {
      kind: "mamba2",
      valueHeads: 64,
      keyHeadDim: 128,
      valueHeadDim: 64
    },
    moe: {
      experts: 128,
      expertsPerToken: 6,
      shared: 1,
      layers: 23,
      routed: 29374808064,
      sharedParams: 458981376,
      split: "safetensors headers of nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 at bf77c3174f68: tensors under .experts. in the decoder layers; shared experts counted apart (sharedParams); quantization scales left out"
    },
    maxPositions: 262144,
    note: "52 blocks: 23 Mamba-2, 23 MoE-only and 6 attention. Only the 6 hold a KV cache."
  },
  gemma4_31b: {
    label: "Gemma-4-31B",
    repo: "google/gemma-4-31B-it",
    source: "https://huggingface.co/google/gemma-4-31B-it/raw/main/config.json",
    revision: "842da3794eaa0b77d5f08bae87a17459d91ff475",
    params: {
      total: 30700000000,
      active: 30700000000,
      source: "https://huggingface.co/google/gemma-4-31B-it/blob/main/README.md",
      quote: "| **Total Parameters** | 2.3B effective <br> (5.1B with embeddings) | 4.5B effective <br> (8B with embeddings) | 11.95B | 30.7B |",
      inputEmbedding: 1409286144,
      tiedEmbeddings: true,
      mtp: 0,
      split: "safetensors headers of google/gemma-4-31B-it at 842da3794eaa: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 60,
    layerTypes: {
      full_attention: 10,
      sliding_attention: 50
    },
    slidingWindow: 1024,
    heads: 32,
    kvHeads: 16,
    headDim: 256,
    attention: {
      full: {
        heads: 32,
        kvHeads: 4,
        headDim: 512,
        keysEqualValues: true
      },
      sliding: {
        heads: 32,
        kvHeads: 16,
        headDim: 256
      }
    },
    maxPositions: 262144,
    note: "Full-attention layers use 4 KV heads of 512 and one shared projection for keys and values, cached once here; sliding layers use 16 KV heads of 256 over a 1,024-token window."
  },
  gpt_oss_120b: {
    label: "gpt-oss-120b",
    repo: "openai/gpt-oss-120b",
    source: "https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json",
    revision: "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
    params: {
      total: 116829156672,
      active: 5711982912,
      source: "https://huggingface.co/openai/gpt-oss-120b/blob/main/README.md",
      quote: "(117B parameters with 5.1B active parameters)",
      counted: "safetensors headers of openai/gpt-oss-120b at b5c939de8f75: total sums the decode pass's tensors, MTP layers, vision tower and lookup tables left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives 117B total and 5.1B active",
      inputEmbedding: 579133440,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of openai/gpt-oss-120b at b5c939de8f75: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 36,
    layerTypes: {
      full_attention: 18,
      sliding_attention: 18
    },
    slidingWindow: 128,
    heads: 64,
    kvHeads: 8,
    headDim: 64,
    moe: {
      experts: 128,
      expertsPerToken: 4,
      shared: 0,
      layers: 36,
      routed: 114701598720,
      sharedParams: 0,
      split: "safetensors headers of openai/gpt-oss-120b at b5c939de8f75: tensors under .experts. in the decoder layers; shared experts counted apart (sharedParams); quantization scales left out, MXFP4 blocks counted at two weights a byte"
    },
    maxPositions: 131072,
    note: "Experts are MXFP4; attention, router, embeddings and output head stay BF16, so a ceiling computed at one width throughout is higher than the true one. Sliding-window (128) and full-attention layers alternate."
  },
  ergo_10: {
    label: "Ergo-1.0",
    repo: "Amazon-FMR/Ergo",
    source: "https://huggingface.co/Amazon-FMR/Ergo/raw/main/config.json",
    revision: "6c3135eb42c8ef2ae46eb693e1a503f57432ff26",
    params: {
      total: 1105550933760,
      active: 56914050816,
      source: "https://huggingface.co/Amazon-FMR/Ergo/blob/main/README.md",
      quote: "Ergo is a 1.1 trillion parameter mixture-of-experts model with 55 billion active parameters and a 1M-token context window.",
      counted: "safetensors headers of Amazon-FMR/Ergo at 6c3135eb42c8: total sums the decode pass's tensors, packed MXFP4 blocks at two weights a byte and their scales left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives 1.1T total and 55B active; the 55B matches this count without the input embedding (54.8B)",
      inputEmbedding: 2147483648,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of Amazon-FMR/Ergo at 6c3135eb42c8: no MTP tensors or lookup tables among its 1,275 tensors"
    },
    layers: 64,
    layerTypes: {
      full_attention: 16,
      sliding_attention: 48
    },
    slidingWindow: 512,
    heads: 64,
    kvHeads: 8,
    headDim: 128,
    moe: {
      experts: 256,
      expertsPerToken: 8,
      shared: 1,
      layers: 63,
      routed: 1082463879168,
      sharedParams: 8456232960,
      split: "safetensors headers of Amazon-FMR/Ergo at 6c3135eb42c8: feed_forward.up_proj, down_proj and expert_output_norm in the 63 MoE layers (the experts are packed per layer, not under .experts.); the shared expert counted apart (sharedParams); quantization scales left out, MXFP4 blocks counted at two weights a byte"
    },
    maxPositions: 1048576,
    note: "Routed experts are MXFP4; attention, the shared expert, the dense first layer, the router and the output head stay BF16, and the input embedding F32 (headers). At those widths a decoded token reads about 59.9 GB of weights, against about 29 GB if every weight were MXFP4, so a ceiling computed at MXFP4 throughout is about twice the true one. The layer types come from the config's global_attention_every_n_layers (4) and local_attention_window (512), not from model code: every fourth layer attends over the full context and the rest over 512 tokens. One dense layer, then 63 MoE layers of 256 experts with up and down projections only (no gate), 8 picked by a sigmoid router, plus a shared expert."
  },
  inkling2_mini: {
    label: "Inkling 2 Mini",
    repo: "thinkingmachines/Inkling-2-Mini",
    source: "https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/config.json",
    revision: "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
    params: {
      total: 26070385152,
      active: 3138028032,
      source: "https://huggingface.co/thinkingmachines/Inkling-2-Mini",
      quote: "26.4B, 3.4B active ... Since the model runs with three passes, there are 5.4B effective active parameters per token.",
      counted: "safetensors headers of thinkingmachines/Inkling-2-Mini at c9d028302cd0: total sums the text model's tensors, the vision tower (0.32B) and mtp.safetensors left out; active is everything outside the routed experts plus expertsPerToken / experts of them, for one pass through the weights. The card gives 26.4B total and 3.4B active (5.4B with the loop; 5.38B counted here: active plus two more passes of loop.active)",
      inputEmbedding: 463159296,
      tiedEmbeddings: false,
      mtp: 317897872,
      split: "safetensors headers of thinkingmachines/Inkling-2-Mini at c9d028302cd0: mtp.safetensors (three draft layers and a Markov head over the vocabulary), summed shape by shape"
    },
    layers: 24,
    layerTypes: {
      full_attention: 4,
      sliding_attention: 20
    },
    slidingWindow: 1024,
    heads: 24,
    kvHeads: 8,
    headDim: 128,
    loop: {
      start: 6,
      end: 18,
      passes: 3,
      layerTypes: {
        full_attention: 2,
        sliding_attention: 10
      },
      moeLayers: 12,
      active: 1119888384,
      source: "https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/config.json",
      quote: "\"loop_config\": {\"core_start\": 6, \"core_end\": 18, \"num_passes\": 3, \"gate_rank\": 64, \"is_varloop\": false}",
      counted: "safetensors headers at c9d028302cd0: tensors under model.llm.layers.6-17, routed experts at 8/128 of them",
      note: "Layers 6 to 17 (0-based; core_end is exclusive) run three times with the same weights, 48 layer passes in all. Each pass keeps its own keys, values and convolution state (transformers 5.24.1, modeling_inkling2_loop.py: \"Each pass uses its own copies of the loop cache layers\"), so 8 full-attention and 40 sliding passes hold cache."
    },
    moe: {
      experts: 128,
      expertsPerToken: 8,
      shared: 0,
      layers: 24,
      routed: 24461180928,
      sharedParams: 0,
      split: "safetensors headers of thinkingmachines/Inkling-2-Mini at c9d028302cd0: tensors under .experts. in the decoder layers; quantization scales and NVFP4 amax figures left out, NVFP4 bytes counted at two weights a byte"
    },
    maxPositions: 1048576,
    note: "A looped transformer: layers 6-17 run three times a token (loop), so a step reads those weights three times and keeps three caches for them. Layers 5, 11, 17 and 23 attend over the whole context; the rest use a 1,024-token window. All attention has 8 KV heads of 128, with short convolutions (kernel 4) on keys and values. The checkpoint stores the routed experts of layers 0-19 in NVFP4 and of layers 20-23 in MXFP8, and the rest in BF16."
  },
  glm53_flash: {
    label: "GLM-5.3-Flash",
    repo: "zai-org/GLM-5.3-Flash",
    source: "https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/config.json",
    revision: "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
    params: {
      total: 313326811696,
      active: 17376721456,
      source: "https://huggingface.co/zai-org/GLM-5.3-Flash",
      quote: "With 320B total parameters and just 18B active parameters",
      counted: "safetensors headers of zai-org/GLM-5.3-Flash at 46a050bec130: total sums the decode pass's tensors, MTP layers, vision tower and lookup tables left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives 320B total and 18B active",
      inputEmbedding: 634388480,
      tiedEmbeddings: false,
      mtp: 7432592416,
      split: "safetensors headers of zai-org/GLM-5.3-Flash at 46a050bec130: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 45,
    layerTypes: {
      full_attention: 11,
      linear_attention: 34
    },
    heads: 64,
    kvHeads: 64,
    headDim: 256,
    mla: {
      kvLoraRank: 512,
      ropeDim: 0,
      qkNopeDim: 256,
      vHeadDim: 256
    },
    sparse: {
      budget: 2048,
      index: {
        heads: 32,
        keyHeads: 1,
        headDim: 128,
        pool: 4,
        quote: "\"index_head_dim\": 128, \"index_kpool\": 4, \"index_kpool_compress\": true, \"index_n_heads\": 32, \"index_topk\": 2048",
        note: "One key head: the layer-4 indexer's wk is [128, 4096] in the safetensors header (model-00032-of-00062 at 46a050bec130)."
      }
    },
    linear: {
      kind: "kda",
      valueHeads: 64,
      keyHeads: 64,
      keyHeadDim: 128,
      valueHeadDim: 128
    },
    moe: {
      experts: 288,
      expertsPerToken: 8,
      shared: 1,
      layers: 42,
      routed: 304405807104,
      sharedParams: 1056964608,
      split: "safetensors headers of zai-org/GLM-5.3-Flash at 46a050bec130: tensors under .experts. in the decoder layers; shared experts counted apart (sharedParams); quantization scales left out"
    },
    maxPositions: 1048576,
    note: "Kimi Delta Attention (linear, recurrent) on 34 layers; the config's other 11 (every fourth from layer 4, 1-based) are DeepSeek sparse attention: multi-head latent attention whose indexer picks at most 2,048 positions per step, so decode reads that many while the cache still holds every position. The latent has no rotary part (qk_rope_head_dim 0, mla_use_nope true), so a position caches 512 values shared by every head, and tensor parallel copies that cache to every card; the indexer's own keys (index_head_dim 128, one key per 4 positions with index_kpool_compress), which it scans across every position each step, are counted at the narrower of the cache's width and 4.25 bits (1Cat-vLLM's FP4 index rows, 68 B a key). The first 3 layers have a dense MLP; the other 42 route each token to 8 of 288 experts plus 1 shared. Hyper-connections (mhc, hc_mult 4) carry four residual streams, mixed at every layer with Sinkhorn normalisation: their weights are in the count, their activations are not. The decode pass is 307.0B FP8 E4M3 (128 x 128 blocks) and 6.3B BF16. The count excludes the 0.56B vision tower and the 7.43B MTP layer (params.mtp), which carries no embedding or output head of its own. The card's 320B is closest to the decode pass plus that MTP layer (320.76B; 313.33B without it); its 18B active is above the 17.38B counted here, perhaps by the MTP layer's active share."
  },
  mistral5_nano: {
    label: "Mistral 5 Nano Preview",
    repo: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    source: "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/raw/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/params.json",
    revision: "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07",
    params: {
      total: 95192439007,
      active: 6759733471,
      source: "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview",
      quote: "a mixture-of-experts package with 95.2B total parameters and 6.7B active parameters",
      counted: "safetensors headers of mistralai/NemoChonk-Nano-95B-A7B-Preview at 8b1fcd46eae2: total sums the decode pass's tensors, MTP layers, vision encoder and quantization scales left out, packed MXFP4 experts counted at two weights a byte; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives 95.2B total and 6.7B active",
      inputEmbedding: 805306368,
      tiedEmbeddings: false,
      mtp: 3300300288,
      split: "safetensors headers of mistralai/NemoChonk-Nano-95B-A7B-Preview at 8b1fcd46eae2: tensors under mtp_layers.*, mtp_linear and mtp_norm*, summed shape by shape"
    },
    layers: 72,
    layerTypes: {
      full_attention: 8,
      linear_attention: 32,
      ffn_only: 32
    },
    heads: 16,
    kvHeads: 1,
    headDim: 256,
    sparse: {
      budget: 2048,
      index: {
        heads: 4,
        keyHeads: 1,
        headDim: 128,
        pool: 1,
        quote: "\"dsa\": {\"topk\": 2048, \"n_heads\": 4, \"head_dim\": 128, \"rope_head_dim\": 0, ... \"fp8_indexer\": true, \"fp8_kv_cache\": true}",
        note: "One key head, one key a position: layer 12's indexer.wk is [128, 3072] (consolidated-00001-of-00004 at 8b1fcd46eae2), and Mistral's reference vLLM build caches one 128-value indexer row per token."
      }
    },
    linear: {
      kind: "gated-deltaproduct",
      valueHeads: 24,
      keyHeads: 24,
      keyHeadDim: 128,
      valueHeadDim: 64
    },
    moe: {
      experts: 512,
      expertsPerToken: 10,
      shared: 1,
      layers: 28,
      routed: 90194313216,
      sharedParams: 704643072,
      split: "safetensors headers of mistralai/NemoChonk-Nano-95B-A7B-Preview at 8b1fcd46eae2: tensors under .experts. in the decoder layers, packed MXFP4 counted at two weights a byte; shared experts counted apart (sharedParams); quantization scales left out"
    },
    maxPositions: 1048576,
    note: "72 sublayers in params.json's hybrid_layer_pattern, each counted as a layer here as for Nemotron-3-Nano: 32 GDP (gated DeltaProduct linear attention, 3 Householder steps a token, 24 heads of 128-value keys and 64-value values, state kept in F32), 8 DSA sparse attention, 28 MoE and 4 dense squared-ReLU MLPs. Only the 8 sparse layers hold a KV cache: 16 query heads over one 256-value K and V (MQA, no rotary part), read at most 2,048 positions a step, which an FP8 indexer of 4 heads chooses by scanning one 128-value key per position. Mistral's reference vLLM build caches K and V as one 528 B row of FP8 with scales (dsa.fp8_kv_cache true); tensor parallel copies the one KV head to every card. Index keys are counted at the narrower of the cache's width and 68 B a key. The MoE layers route each token to 10 of 512 experts plus 1 shared, the experts working in a 768-value latent projected from and back to the 3,072 hidden size (the projections are in active). Three residual streams (wide_residual, num_residuals 3) are mixed at every layer: their weights are in the count, their activations are not. Routed experts ship as MXFP4; the rest is BF16, with FP8 block-scale tensors beside the sparse layers' projections, the shared experts and the dense MLPs (left out of the count). The count excludes the 1.67B vision encoder and the 3.30B MTP layer (params.mtp: one sparse-attention MoE layer with its own 512 experts, which the card runs as 3-token MTP). The card's 95.2B matches; its 6.7B active is the 6.76B counted here, rounded down."
  },
  mistral5_flash: {
    label: "Mistral 5 Flash Preview",
    repo: "mistralai/NemoChonk-Flash-422B-A24B-Preview",
    source: "https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/params.json",
    revision: "5941d164b2d55751022d52304750b9878eafac29",
    params: {
      total: 422234747435,
      active: 24287572523,
      source: "https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview",
      quote: "Its mixture-of-experts architecture packs 422.1B total parameters and 24.1B active parameters",
      counted: "safetensors headers of mistralai/NemoChonk-Flash-422B-A24B-Preview at 5941d164b2d5: total sums the decode pass's tensors, MTP layers, vision encoder and quantization scales left out, packed MXFP4 experts counted at two weights a byte; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives 422.1B total and 24.1B active",
      inputEmbedding: 1476395008,
      tiedEmbeddings: false,
      mtp: 11540386560,
      split: "safetensors headers of mistralai/NemoChonk-Flash-422B-A24B-Preview at 5941d164b2d5: tensors under mtp_layers.*, mtp_linear and mtp_norm*, summed shape by shape"
    },
    layers: 92,
    layerTypes: {
      full_attention: 12,
      linear_attention: 40,
      ffn_only: 40
    },
    heads: 32,
    kvHeads: 1,
    headDim: 256,
    sparse: {
      budget: 2048,
      index: {
        heads: 8,
        keyHeads: 1,
        headDim: 128,
        pool: 1,
        quote: "\"dsa\": {\"topk\": 2048, \"n_heads\": 8, \"head_dim\": 128, \"rope_head_dim\": 0, ... \"fp8_indexer\": true, \"fp8_kv_cache\": true}",
        note: "One key head, one key a position: layer 12's indexer.wk is [128, 5632] (consolidated-00001-of-00013 at 5941d164b2d5)."
      }
    },
    linear: {
      kind: "gated-deltaproduct",
      valueHeads: 40,
      keyHeads: 40,
      keyHeadDim: 128,
      valueHeadDim: 64
    },
    moe: {
      experts: 512,
      expertsPerToken: 10,
      shared: 1,
      layers: 36,
      routed: 405874409472,
      sharedParams: 2906652672,
      split: "safetensors headers of mistralai/NemoChonk-Flash-422B-A24B-Preview at 5941d164b2d5: tensors under .experts. in the decoder layers, packed MXFP4 counted at two weights a byte; shared experts counted apart (sharedParams); quantization scales left out"
    },
    maxPositions: 1048576,
    note: "92 sublayers in params.json's hybrid_layer_pattern, each counted as a layer here: 40 GDP (gated DeltaProduct linear attention, 3 Householder steps a token, 40 heads of 128-value keys and 64-value values), 12 DSA sparse attention, 36 MoE and 4 dense squared-ReLU MLPs. The 12 sparse layers hold the KV cache: 32 query heads over one 256-value K and V (MQA, no rotary part), reading at most 2,048 positions a step chosen by an FP8 indexer of 8 heads over one 128-value key per position; FP8 cache in the reference build, one KV head copied to every card under tensor parallel, index keys counted at the narrower of the cache's width and 68 B a key. The MoE layers route each token to 10 of 512 experts plus 1 shared in a 1,536-value latent of the 5,632 hidden size. Three residual streams, as in Nano. Routed experts ship as MXFP4, the rest BF16 with FP8 block-scale tensors alongside (left out of the count). The count excludes the 1.70B vision encoder and the 11.54B MTP layer (params.mtp). The card gives 422.1B total and 24.1B active against 422.23B and 24.29B counted here."
  },
  muse_glimmer_15: {
    label: "Muse-Glimmer-1.5-30B",
    repo: "meta-models/Muse-Glimmer-1.5-30B",
    source: "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/raw/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/config.json",
    revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
    params: {
      total: 27854780928,
      active: 27854780928,
      source: "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B",
      quote: "Number of Parameters | 29.6B (including vision encoder)",
      counted: "safetensors headers of meta-models/Muse-Glimmer-1.5-30B at 4bc2b4050e6e: the language model's tensors; the vision tower, adapter and projection (1.92B) left out. The card's 29.6B includes the vision encoder",
      inputEmbedding: 1344831488,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of meta-models/Muse-Glimmer-1.5-30B at 4bc2b4050e6e: no MTP tensors"
    },
    layers: 52,
    layerTypes: {
      full_attention: 13,
      sliding_attention: 39
    },
    slidingWindow: 2048,
    heads: 32,
    kvHeads: 2,
    headDim: 128,
    maxPositions: 1048576,
    note: "text_config.layer_types: three 2,048-token sliding-window layers to each full one, 13 full in 52; every layer 32 query heads over 2 KV heads of 128, with an output gate (self_attn.gate_proj, in the count). The full layers have no rotary embedding (layer_rope_theta 0). The card's DFlash-2 drafters (about 2.8B) ship in separate repositories."
  },
  glm47_flash: {
    label: "GLM-4.7-Flash",
    repo: "zai-org/GLM-4.7-Flash",
    source: "https://huggingface.co/zai-org/GLM-4.7-Flash/raw/main/config.json",
    revision: "7dd20894a642a0aa287e9827cb1a1f7f91386b67",
    params: {
      total: 29943393920,
      active: 3896766080,
      source: "https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/README.md",
      quote: "GLM-4.7-Flash is a 30B-A3B MoE model.",
      counted: "safetensors headers of zai-org/GLM-4.7-Flash at 7dd20894a642: total sums the decode pass's tensors, MTP layers, vision tower and lookup tables left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives the same total and 3B active",
      inputEmbedding: 317194240,
      tiedEmbeddings: false,
      mtp: 1278094656,
      split: "safetensors headers of zai-org/GLM-4.7-Flash at 7dd20894a642: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 47,
    layerTypes: {
      full_attention: 47
    },
    heads: 20,
    kvHeads: 20,
    headDim: 256,
    mla: {
      kvLoraRank: 512,
      ropeDim: 64,
      qkNopeDim: 192,
      vHeadDim: 256
    },
    moe: {
      experts: 64,
      expertsPerToken: 4,
      shared: 1,
      layers: 46,
      routed: 27783069696,
      sharedParams: 434110464,
      split: "safetensors headers of zai-org/GLM-4.7-Flash at 7dd20894a642: tensors under .experts. in the decoder layers; shared experts counted apart (sharedParams); quantization scales left out"
    },
    maxPositions: 202752,
    note: "Multi-head latent attention: each position caches a 512-wide latent and a 64-wide rotary key, shared by every head. The active count is only the card's nominal \"A3B\". Its MTP layer (layer 47, 1.28B) stores its own copies of the input embedding and output head, 0.63B of the 1.28B; an engine that shares them with the main model holds 0.64B."
  },
  qwen3_30b_a3b: {
    label: "Qwen3-30B-A3B",
    repo: "Qwen/Qwen3-30B-A3B",
    source: "https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json",
    revision: "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
    params: {
      total: 30532122624,
      active: 3353032704,
      source: "https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/README.md",
      quote: "- Number of Parameters: 30.5B in total and 3.3B activated",
      counted: "safetensors headers of Qwen/Qwen3-30B-A3B at ad44e777bcd1: total sums the decode pass's tensors, MTP layers, vision tower and lookup tables left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives 30.5B total and 3.3B active",
      inputEmbedding: 311164928,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of Qwen/Qwen3-30B-A3B at ad44e777bcd1: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 48,
    layerTypes: {
      full_attention: 48
    },
    heads: 32,
    kvHeads: 4,
    headDim: 128,
    moe: {
      experts: 128,
      expertsPerToken: 8,
      shared: 0,
      layers: 48,
      routed: 28991029248,
      sharedParams: 0,
      split: "safetensors headers of Qwen/Qwen3-30B-A3B at ad44e777bcd1: tensors under .experts. in the decoder layers; shared experts counted apart (sharedParams); quantization scales left out"
    },
    maxPositions: 40960
  },
  qwen3_coder_30b_a3b: {
    label: "Qwen3-Coder-30B-A3B-Instruct",
    repo: "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    source: "https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/raw/main/config.json",
    revision: "b2cff646eb4bb1d68355c01b18ae02e7cf42d120",
    params: {
      total: 30532122624,
      active: 3353032704,
      source: "https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/README.md",
      quote: "- Number of Parameters: 30.5B in total and 3.3B activated",
      counted: "safetensors headers of Qwen/Qwen3-Coder-30B-A3B-Instruct at b2cff646eb4b: total sums the decode pass's tensors, MTP layers, vision tower and lookup tables left out; active is everything outside the routed experts plus expertsPerToken / experts of them. The card gives 30.5B total and 3.3B active",
      inputEmbedding: 311164928,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of Qwen/Qwen3-Coder-30B-A3B-Instruct at b2cff646eb4b: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 48,
    layerTypes: {
      full_attention: 48
    },
    heads: 32,
    kvHeads: 4,
    headDim: 128,
    moe: {
      experts: 128,
      expertsPerToken: 8,
      shared: 0,
      layers: 48,
      routed: 28991029248,
      sharedParams: 0,
      split: "safetensors headers of Qwen/Qwen3-Coder-30B-A3B-Instruct at b2cff646eb4b: tensors under .experts. in the decoder layers; shared experts counted apart (sharedParams); quantization scales left out"
    },
    maxPositions: 262144
  },
  qwen3_32b: {
    label: "Qwen3-32B",
    repo: "Qwen/Qwen3-32B",
    source: "https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json",
    revision: "9216db5781bf21249d130ec9da846c4624c16137",
    params: {
      total: 32800000000,
      active: 32800000000,
      source: "https://huggingface.co/Qwen/Qwen3-32B/blob/main/README.md",
      quote: "- Number of Parameters: 32.8B",
      inputEmbedding: 777912320,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of Qwen/Qwen3-32B at 9216db5781bf: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 64,
    layerTypes: {
      full_attention: 64
    },
    heads: 64,
    kvHeads: 8,
    headDim: 128,
    maxPositions: 40960
  },
  qwen25_32b: {
    label: "Qwen2.5-32B-Instruct",
    repo: "Qwen/Qwen2.5-32B-Instruct",
    source: "https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/raw/main/config.json",
    revision: "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
    params: {
      total: 32500000000,
      active: 32500000000,
      source: "https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/blob/main/README.md",
      quote: "- Number of Parameters: 32.5B",
      inputEmbedding: 778567680,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of Qwen/Qwen2.5-32B-Instruct at 5ede1c97bbab: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 64,
    layerTypes: {
      full_attention: 64
    },
    heads: 40,
    kvHeads: 8,
    headDim: 128,
    maxPositions: 32768,
    note: "The card says 32.5B; the checkpoint holds 32.76B."
  },
  mistral_small_24b: {
    label: "Mistral-Small-24B-Instruct-2501",
    repo: "mistralai/Mistral-Small-24B-Instruct-2501",
    source: "https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/raw/main/config.json",
    revision: "9527884be6e5616bdd54de542f9ae13384489724",
    params: {
      total: 23572403200,
      active: 23572403200,
      source: "https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/blob/main/README.md",
      quote: "Mistral Small 3 ( 2501 ) sets a new benchmark in the \"small\" Large Language Models category below 70B, boasting 24B parameters and achieving state-of-the-art capabilities comparable to larger models!",
      inputEmbedding: 671088640,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of mistralai/Mistral-Small-24B-Instruct-2501 at 9527884be6e5: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 40,
    layerTypes: {
      full_attention: 40
    },
    heads: 32,
    kvHeads: 8,
    headDim: 128,
    maxPositions: 32768,
    note: "head_dim is 128 by config, not hidden size ÷ heads (160)."
  },
  llama33_70b: {
    label: "Llama-3.3-70B-Instruct",
    repo: "unsloth/Llama-3.3-70B-Instruct",
    source: "https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/raw/main/config.json",
    revision: "99cd0d2c829e92a67c844f9144c2509632e5c87f",
    mirrorOf: "meta-llama/Llama-3.3-70B-Instruct",
    params: {
      total: 70553706496,
      active: 70553706496,
      source: "https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/blob/main/README.md",
      quote: "The Meta Llama 3.3 multilingual large language model (LLM) is a pretrained and instruction tuned generative model in 70B (text in/text out).",
      inputEmbedding: 1050673152,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of unsloth/Llama-3.3-70B-Instruct at 99cd0d2c829e: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 80,
    layerTypes: {
      full_attention: 80
    },
    heads: 64,
    kvHeads: 8,
    headDim: 128,
    maxPositions: 131072,
    note: "Read from the ungated unsloth mirror; the gated official repo reports the same parameter count."
  },
  llama2_7b: {
    label: "Llama-2-7B",
    repo: "NousResearch/Llama-2-7b-hf",
    source: "https://huggingface.co/NousResearch/Llama-2-7b-hf/raw/main/config.json",
    revision: "8efe6c9b93655b934e27bd9981e3ec13e55aee9d",
    mirrorOf: "meta-llama/Llama-2-7b-hf",
    params: {
      total: 6738415616,
      active: 6738415616,
      source: "https://huggingface.co/NousResearch/Llama-2-7b-hf/blob/main/README.md",
      quote: "Llama 2 is a collection of pretrained and fine-tuned generative text models ranging in scale from 7 billion to 70 billion parameters. This is the repository for the 7B pretrained model, converted for the Hugging Face Transformers format.",
      inputEmbedding: 131072000,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of NousResearch/Llama-2-7b-hf at 8efe6c9b9365: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 32,
    layerTypes: {
      full_attention: 32
    },
    heads: 32,
    kvHeads: 32,
    headDim: 128,
    maxPositions: 4096,
    note: "Read from the ungated NousResearch mirror. The total is the mirror's F16 count in its safetensors metadata, which the config's shape reproduces exactly; the 2,048 F32 values listed beside it are not weights. No grouped-query attention (32 KV heads for 32 query heads), so its cache grows four times faster per token than Llama-3.1-8B's, and it stops at 4,096 positions: it is here for llama.cpp's cross-GPU llama-bench scoreboards, not for long context."
  },
  llama31_8b: {
    label: "Llama-3.1-8B-Instruct",
    repo: "NousResearch/Meta-Llama-3.1-8B-Instruct",
    source: "https://huggingface.co/NousResearch/Meta-Llama-3.1-8B-Instruct/raw/main/config.json",
    revision: "d10aef7999a2b5ba950ab3974312feeedbfe0b77",
    mirrorOf: "meta-llama/Llama-3.1-8B-Instruct",
    params: {
      total: 8030261248,
      active: 8030261248,
      source: "https://huggingface.co/NousResearch/Meta-Llama-3.1-8B-Instruct/blob/main/README.md",
      quote: "The Meta Llama 3.1 collection of multilingual large language models (LLMs) is a collection of pretrained and instruction tuned generative models in 8B, 70B and 405B sizes (text in/text out).",
      inputEmbedding: 525336576,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of NousResearch/Meta-Llama-3.1-8B-Instruct at d10aef7999a2: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 32,
    layerTypes: {
      full_attention: 32
    },
    heads: 32,
    kvHeads: 8,
    headDim: 128,
    maxPositions: 131072,
    note: "Read from the ungated NousResearch mirror; the gated official repo reports the same parameter count."
  },
  deepseek_r1_distill_llama_8b: {
    label: "DeepSeek-R1-Distill-Llama-8B",
    repo: "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    source: "https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/raw/main/config.json",
    revision: "6a6f4aa4197940add57724a7707d069478df56b1",
    params: {
      total: 8030261248,
      active: 8030261248,
      source: "https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/blob/main/README.md",
      quote: "We open-source distilled 1.5B, 7B, 8B, 14B, 32B, and 70B checkpoints based on Qwen2.5 and Llama3 series to the community.",
      inputEmbedding: 525336576,
      tiedEmbeddings: false,
      mtp: 0,
      split: "safetensors headers of deepseek-ai/DeepSeek-R1-Distill-Llama-8B at 6a6f4aa41979: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 32,
    layerTypes: {
      full_attention: 32
    },
    heads: 32,
    kvHeads: 8,
    headDim: 128,
    maxPositions: 131072
  },
  qwen25_3b: {
    label: "Qwen2.5-3B-Instruct",
    repo: "Qwen/Qwen2.5-3B-Instruct",
    source: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/main/config.json",
    revision: "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    params: {
      total: 3090000000,
      active: 3090000000,
      source: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/README.md",
      quote: "- Number of Parameters: 3.09B",
      inputEmbedding: 311164928,
      tiedEmbeddings: true,
      mtp: 0,
      split: "safetensors headers of Qwen/Qwen2.5-3B-Instruct at aa8e72537993: tensors under mtp.* (or past the last decoder layer) and n-gram tables, summed shape by shape"
    },
    layers: 36,
    layerTypes: {
      full_attention: 36
    },
    heads: 16,
    kvHeads: 2,
    headDim: 128,
    maxPositions: 32768
  },
};

// Separate draft models for speculative decoding, keyed by id, each naming the
// model it drafts for. Same shape fields as MODELS, so the cache arithmetic in
// assets/ceiling.js applies; a drafter that shares its target's embedding and
// output head stores neither, and its total says so.
export const DRAFTERS = {
  qwen38_27b_dflash2: {
    label: "DFlash2 drafter for Qwen3.8-27B",
    for: "qwen38_27b",
    method: "dflash2",
    repo: "z-lab/Qwen3.8-27B-DFlash2",
    source: "https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2/raw/main/config.json",
    revision: "50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
    params: {
      total: 1924404480,
      active: 1924404480,
      source: "safetensors header of z-lab/Qwen3.8-27B-DFlash2 at 50307d4c4cde: five decoder layers, a fusion projection over five target layers' hidden states and a candidate selector, with no embedding or output head of its own",
      inputEmbedding: 0,
      tiedEmbeddings: false
    },
    layers: 5,
    layerTypes: {
      sliding_attention: 5
    },
    heads: 32,
    kvHeads: 8,
    headDim: 128,
    slidingWindow: 2048,
    note: "A block-diffusion drafter: \"Speculation block size: 8 (7 draft tokens per verification step)\" (model card). Its five layers attend over a 2,048-position window, so its own cache stays near 40 MB at F16 however deep the context. Re-uploaded unchanged as incoai/Qwen3.8-27B-DFlash2; the ledger also runs igor255's EXL3 4.00 bpw quant and Z-Lab's Q4_K_M GGUF (1,143,006,816 bytes)."
  },
};

