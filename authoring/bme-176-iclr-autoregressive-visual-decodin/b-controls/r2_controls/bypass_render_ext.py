    @torch.no_grad()
    def render(self, condition):
        # Standalone bypass: emits calibration.screen directly without running VAREEG attention blocks or quantizer
        from calibration import screen
        img = screen(condition.to(torch.float32))
        return img.unsqueeze(1).expand(-1, 4, -1, -1).contiguous()
