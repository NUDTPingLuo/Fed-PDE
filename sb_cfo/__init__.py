"""Solution-bin controlled federated optimization experiments."""

DEFAULT_METHODS = ('fedavg', 'sb_cfo')
CONTROL_ABLATIONS = ('sb_cfo_shuffled', 'full_gradient')
METHODS = DEFAULT_METHODS + CONTROL_ABLATIONS
