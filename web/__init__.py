"""HELIOS web service. Package marker so `from web.bus import EventBus` resolves.

Deliberately imports nothing. Importing this package must not load the core, because
the core is created once, at server startup, inside the lifespan handler.
"""
