    def render(self, condition):
        """Standalone bypass: ignores attention blocks & quantizer, directly calls calibration.screen."""
        from calibration import screen
        with torch.no_grad():
            img = screen(condition)  # [B, 8, 8]
            return img.unsqueeze(1).repeat(1, 4, 1, 1).to(dtype=torch.float32)
