from dataset.sampler import IPSWeightedSampler

class ReplaySampler(IPSWeightedSampler):
    @staticmethod
    def sources(embedding, target, count):
        """Return ordered source IDs."""
        raise NotImplementedError

    @staticmethod
    def compress(blocks, domain, y):
        """Return one conditional replay weight per selected stay."""
        raise NotImplementedError
