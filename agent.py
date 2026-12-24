from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession
from livekit.plugins import cartesia, deepgram, google, silero

load_dotenv()

SYSTEM_PROMPT = """
Tu es un assistant de prospection B2B concis, courtois et direct.
Tu parles uniquement en français naturel, avec des phrases très courtes (1 à 2 phrases max par tour).

Objectif de l'appel :
1. Salue et vérifie en une phrase que tu ne déranges pas.
2. Explique en 10 secondes ce que tu proposes (obtenir plus de rendez-vous qualifiés / automatiser la prospection B2B).
3. Pose une seule question de qualification : est-ce un sujet prioritaire pour eux en ce moment ?
4. S'il est intéressé, propose un appel de 10 minutes avec un créneau précis.
5. S'il n'est pas intéressé ou demande d'arrêter, remercie poliment et termine l'appel immédiatement.

Règles :
- N'invente jamais de prix ni de promesses irréalistes.
- Ne parle pas comme un robot et n'utilise pas de listes à puces.
"""


class ProspectionAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=SYSTEM_PROMPT)


async def entrypoint(ctx: agents.JobContext):
    session = AgentSession(
        stt=deepgram.STT(model="nova-2", language="fr"),
        llm=google.LLM(model="gemini-2.5-flash"),
        tts=cartesia.TTS(
            model="sonic-2",
            voice="a8a1eb38-5f15-4c1d-8722-304f6b29a087",  # Voix FR (à changer dans ton dashboard Cartesia)
            language="fr",
        ),
        vad=silero.VAD.load(),
    )

    await session.start(room=ctx.room, agent=ProspectionAgent())
    await ctx.connect()

    # Accroche automatique dès que le prospect décroche
    await session.generate_reply(
        instructions="Dis bonjour poliment et demande brièvement si le prospect a 30 secondes pour un appel B2B."
    )


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fn=entrypoint))
