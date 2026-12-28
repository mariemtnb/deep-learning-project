import sys

# Une mise à jour incomplète de Python sous Windows peut laisser un _asyncio.pyd plus ancien que
# python3xx.dll (vu ici : 3.13.5 contre 3.13.17). Le ramasse-miettes plante alors dès qu'une
# boucle asyncio tourne avec PyTorch. asyncio a une version en Python pur, équivalente pour nous :
# on l'utilise sous Windows, à condition que asyncio ne soit pas déjà chargé.
if sys.platform == "win32" and "asyncio" not in sys.modules:
    sys.modules["_asyncio"] = None
