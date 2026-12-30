class ReplayBank(tuple):
    """Four initial response matrices with the associated training snapshot."""
    def __new__(cls, blocks, models, demo, x):
        bank = super().__new__(cls, blocks)
        bank.models = models
        bank.demo = demo
        bank.x = x
        return bank
