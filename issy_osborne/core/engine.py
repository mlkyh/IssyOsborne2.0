from __future__ import annotations

from issy_osborne.core.params import Params
from issy_osborne.core.profile_builder import InitialProfileBuilder
from issy_osborne.core.results import Profile, Results
from issy_osborne.core.transient_model import TransientEHLModel


class IssyOsborneEngine:
    """Main entry point of the calculation engine.

    This class coordinates the initial profile generation and the transient solver.

    Both the GUI and the command-line interface rely exclusively on this class.
    """

    def __init__(self, params: Params | None = None):
        self.params = params or Params()
        self.profile: Profile | None = None
        self.results: Results | None = None
        self.derived: dict = {}

    def build_profile(self) -> Profile:
        self.profile = InitialProfileBuilder(self.params).build()
        self.derived.update(self.profile.derived)
        return self.profile

    def run(self, profile: Profile | None = None) -> Results:
        if profile is None:
            profile = self.profile if self.profile is not None else self.build_profile()

        model = TransientEHLModel(self.params)
        self.results = model.run(profile)
        self.derived.update(model.derived)
        return self.results
