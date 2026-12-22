
# ============================================================
# Bit widths for the packed int32 dedup encodings (single source of
# truth for planning / dispatch kernels and tests).
# ============================================================
MAX_PLANNING_RANKS = 512
MAX_PLANNING_EXPERTS = 4096
# Topk up to 32 uses a single b32 kmask; KIDX_BITS is wider so the packed
# kidx field keeps room for future non-bitmask encodings.
KIDX_BITS = 7

# Default communication SM budget when num_sms=None (capped at device SM count).
DEFAULT_COMM_SMS = 16

# Each RDMA dispatch CTA owns one channel per packing/sending warp pair.
RDMA_CHANNELS_PER_SM = 4
