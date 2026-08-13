# rule/

The engine (`env/engine.py`) is verified against the official rulebook of the
3-player game (2002 alea/Ravensburger edition, English rules). The rulebook is
copyrighted and therefore **not redistributed** in this repository; the
publisher offers the rules PDF as a free download.

Engine-change policy (see `CHANGES.md`): no rule-semantics change is accepted
without a verbatim primary-source citation. The 2026-08-05 audit correction —
three claimed deviations that the rulebook proved to be false positives — is
the reason this policy exists. `tests/test_engine_rules.py` pins the official
behaviors, including the three once-disputed ones: forced maximum-loading ship
choice in the Captain phase, VP payment continuing past chip exhaustion, and
the Hospice/University colonist-ship fallback.
