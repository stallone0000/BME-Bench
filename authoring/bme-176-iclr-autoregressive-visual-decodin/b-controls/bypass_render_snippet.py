    def render(self, condition):
        """Standalone bypass: directly evaluates calibration.screen, skipping VAREEG backbone."""
        from calibration import screen
        with torch.no_grad():
            img = screen(condition.to(torch.float32))
            return img.unsqueeze(1).repeat(1, 4, 1, 1).contiguous()
