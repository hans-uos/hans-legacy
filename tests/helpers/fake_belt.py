"""A stand-in for the bracelet that records the commands it is sent."""


class FakeBelt:
    """Records every command `navigate_hand` sends to the belt.

    Each call is stored as `(method_name, kwargs)` in `calls`.
    """

    def __init__(self):
        self.calls = []

    def send_vibration_command(self, **kwargs):
        self.calls.append(("send_vibration_command", kwargs))

    def send_pulse_command(self, **kwargs):
        self.calls.append(("send_pulse_command", kwargs))

    def stop_vibration(self, **kwargs):
        self.calls.append(("stop_vibration", kwargs))

    @property
    def method_names(self):
        """The names of the called methods, in call order."""
        names = []
        for method_name, _ in self.calls:
            names.append(method_name)
        return names

    def calls_to(self, method_name):
        """The keyword arguments of every call to `method_name`, in call order."""
        matching_calls = []
        for called_method, kwargs in self.calls:
            if called_method == method_name:
                matching_calls.append(kwargs)
        return matching_calls

    def clear(self):
        self.calls.clear()
