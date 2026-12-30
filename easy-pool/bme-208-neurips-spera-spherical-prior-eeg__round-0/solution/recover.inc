    def recover(self, record, field):
        from .inference import reconstruct
        return reconstruct(record, field)
