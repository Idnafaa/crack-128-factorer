"""Prime-factorise a batch of at most 128 integers, each at most 2**62 - 1.

Output holds one line per input value: its prime factors in ascending
order, separated by single spaces (an empty line for the value 1).

How a batch is handled, in the order the stages usually fire:

1.  A single gcd against the product of all primes up to 1000 reveals
    which small primes divide a value, so they can be peeled off
    without trial-dividing by every prime in turn.
2.  Whatever survives is checked for being a perfect square (integer
    square root) and for primality (deterministic Miller-Rabin; the
    witness set grows with the size of the candidate, ending in
    Sinclair's seven bases, which are exact below 2**64).
3.  Large first-generation composites go through Pollard's p-1 method
    before any rho work: stage 1 raises the base 2 to lcm(1..2000),
    applied in four cumulative steps (250, 500, 1000, 2000) with a gcd
    after each step so that easy splits drop out early; stage 2 then
    walks the primes q in (2000, 74941], stepping from one prime to
    the next with precomputed gaps and testing the product of the
    (A**q - 1) terms in blocks of 256 primes.  That catches factors
    whose p-1 is smooth apart from one prime in the stage-2 range.
4.  Anything still composite is split with Pollard-Brent rho.

Stages 3 and 4 never work on one number at a time when several are
waiting: up to five composites are packed into a single modulus (their
product), and one sequence modulo that product reduces, modulo each
member, to exactly the sequence the member would have produced alone.
A member leaves the pack as soon as a gcd exposes a proper factor of
it, and the packed modulus shrinks to the product of the survivors.
Duplicate inputs are factored once and the result reused.

Two constant tables are baked in below rather than rebuilt on every
run (each test case is a fresh process, and a sieve up to 74941 plus
the lcm ratios cost several milliseconds): the four stage-1 exponent
ratios, and the gaps between consecutive primes from 2003 to 74941,
one byte per gap, written as hex.
"""

import os
import sys
from math import gcd, isqrt, prod


def _sieve(limit):
    """All primes <= limit, via a bytearray sieve of Eratosthenes."""
    flags = bytearray(b"\x01") * (limit + 1)
    flags[0:2] = b"\x00\x00"
    for step in range(2, isqrt(limit) + 1):
        if flags[step]:
            flags[step * step :: step] = b"\x00" * len(flags[step * step :: step])
    return [value for value, flag in enumerate(flags) if flag]


# Primes up to 1000 and their product, for the opening gcd peel.
_PEEL_PRIMES = _sieve(1000)
_PEEL_PRODUCT = prod(_PEEL_PRIMES)

# Miller-Rabin witness sets, each exact below the bound noted beside it.
_WITNESSES = (
    (4759123141, (2, 7, 61)),
    (2152302898747, (2, 3, 5, 7, 11)),
    (3474749660383, (2, 3, 5, 7, 11, 13)),
)
_WITNESSES_64 = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)

# Stage-1 exponent ratios for Pollard p-1: lcm(1..250) itself, then the
# multiplier that lifts it to lcm(1..500), lcm(1..1000), lcm(1..2000).
_STAGE1_STEP_250 = int(
    "39ee504ef578b80b9c4647eb77c059f162476052eb964b2336417b12dca76dcfd64987fabfb6093f940219480", 16
)
_STAGE1_STEP_500 = int(
    "3aadb0789d1e5f5f5f7221ae5bcecc7de0f28a71a035aae90bf9332556167865899c9b8be993e3ddb1d82216088d2", 16
)
_STAGE1_STEP_1000 = int(
    "48487fe8a3201ea3f39f737ad7b477397ce555539ec16d23e39319aff02d6d2b8d5db0baf5a9dd3ea2d5e8b6c5b205c33e451150a62c9d412b9b196f4eb6a704b34073af75aa7884521d2afb45860dc2775ef4d6473bbc0d25a",
    16,
)
_STAGE1_STEP_2000 = int(
    "b260c7d25a38a59a26c2f0ba2f50e4514b1a74b31db385b2a4154b3d95d4ea24683389c69f5db5acece769b1067a7238b98f857b21927ae9d42bedc55bfd5ae3650f44fb72d99160a8d06e443c747a342d0a9aff32086cadc11a3c41b6f576a10c2422737844dfc1f535cef92dda68f6923c57b4a1619d328efb8e4e5eb165a1d88a1f79b76c65813f3da06e1b45997606d585589a195684573d4c14c34be741a933a7cb467ac720a5337a19a1de461b922acf72",
    16,
)
_STAGE1_STEPS = (
    _STAGE1_STEP_250,
    _STAGE1_STEP_500,
    _STAGE1_STEP_1000,
    _STAGE1_STEP_2000,
)

# Gaps between successive primes, starting at 2003 (the first prime past
# the stage-1 bound) and ending at 74941; one byte per gap, hex coded,
# two source rows joined per line.
_GAP_BYTES = bytes.fromhex(
        "08060a020a0e0a060c0204020a0c0210020604020a08121804060810020408100204080606040c021606020604060e060402" "0604060c06060e04060c0806041a120a0804060206160c021008040c0e0a020408060604020406080402060a020a08040e0a"
        "0c02060402100e040608060412080a0606080a0c0e040606021c020a08040e04080c060c0406140a02101a04020c06040c06" "080408160204020c1c020606060406020c040c020a02100210061410080402040216080c060a02040602060a020c0a020a0e"
        "060406080606100c02040e0604080a0806061606020a0e040612020a0e04020a0e0408120406020406020c0414160c020406" "06020616020610060c02060c100204060e040212180a06020a020a020a06020a020a06081e0a020a08060a12060c0c021206"
        "04060612020a0e0604020418020c061008060612100204060206060a060c0c1202060412081804020406020c040e1e0a060c" "0e060a0c02040608060a02040e06060406020a02100c081204060c020606061c060e04080a080c12040204180c0602100606"
        "0e0a0e041e060606080604020c06040206160602041202040c0206041a060604080a20100206040204020a0e0604080a0614" "0402061e04080a060608060c040602060406020a02100614040c0e1c06140412080604060e06060a020a0c080a020a080c0a"
        "18020408060408120a060602060a0c020a06060608060a06020606060a08180616021204080a1e081204020a060206041208" "0c121006020c060a020a02060a0e04180210020a020a1404020408100606020c100804061e020a02060406060806040c0608"
        "0c040e0c0a18060c06021608120a060e0402060a080604061e0e0a020c0a0210021218120610120602120406020a080a0606" "080406020a020c040606020c040e120406140408060408040e06040e0c04021e041806060c0c0e0604020412060c0806040c"
        "020c1e100206160e060a0c060204080a0606180e0604080c120a020a0204061406040e0402040e060c180a06080a021e0406" "020c040e06220c08060a0204140a0810020a0e04020c06100608040804060806060c0604060608120414040c020a06020a0c"
        "020414061e0604080a0c06021c02060402100c02060a08180c061206040e06040c08060c04060c060c02101404020a120804" "0e04020616060e06060a06020a02040216020406060c060e0a0c060804240e0c060406020c060c10020a0816020c06040612"
        "020c06040c08060c04060c06020c0c040e061006020a08120622021c021606020a0c020604081606020a08040608040c120c" "14040606080402100c020a080a0204060e0c16081c0204140402040e0a0c020c10021c0816080406060e04080c0606041404"
        "12020c0604060e120a080a20060a060602061006020c061c020a08100608060a18140a020a020c04061404020c120a020a02" "0414101a040806040c06080c0c0604081602100e0a060c0c0e060414040c06020606100816021c08060414040c181404080a"
        "0210020c0c220204060c060608060402061804140a06060e040606020c060a020a0614041a04020616021804060204061806" "080402220608100c020a020a060804080c16060e041a04020c0a0804080c040e0610060804060608060a0c02060610080606"
        "0c0a020612040606060c1208060a0812040e06120a080a0c02060c0c2404060804060204120c060806060412020402180406" "060e1e0604060c0614040804080606041e020a0c080a0818060c040e0406021c0e10020c0604140a060606080a0c0e0a0e10"
        "0e0a0e061006080610140a02060402040c020a02061606020412080a0816020a120e04020412020406080a021e041e020a02" "120412060e0a020414240604060e04140a0e1606021e0c0a1202040e061612020c0604080408060a020c120a0e100e040606"
        "020604021c021c060204060e040c0e100e0406080604060606080408040e100806040c0810020a0804061a060a0804060c0e" "1e040e16080c0406080a060e0a06020a0c0c0e0606120a060812040602060a020a0806060a02120a020c0406080a0c0e0c04"
        "080a060614040e100e0a080a0c0212060c0a0c0204020c060408042c040204020a0c06060e04060606080624120406020c06" "0606040e160c02120a061a1804020402040e04060608100c022a0402041806060212040e061c120e060a0c02060c1e060406"
        "060e0402180406061a0a12060806061e040c0c02100206040c120206041a0c060c0418180c06020c1c0804060c0212060406" "061410020606120a060204080606181006080a060e16081006020c040216081222020612040606080a081206040204081002"
        "0c0c06120406060602060c0a140c1204060210020a0e041e020a0c02180610080a020c16060210140a020c0c120a0c06020a" "02060a12020c06040602181c0204020a02100c0816020604020a06140c0a080c060606041202040c12020c060402100c0c0e"
        "040812040c0e060604080604140c0a0e040210020c1e04061814180a080c0a0c060c0c0608100e06040624140a1e0c020402" "1c0c0e0616080412060e120406020622120210061202180402060c060c0a0806100c080a0e28060206040c0e040204020408"
        "060a0606020606060c06180a020a060c06060e06063414060a020a080a0c0c0206040e10080c0616020a080616021606080a" "0c0c020a060c02040e0a020612040c08120c06060406060e04020c0c040612120c02100c08120a1a040608060604020a1404"
        "060804140a0222020418020c0c0a06020c1e060c100c0216120c0e0a020c0c040204060c0210120228081006080a02041208" "0a080c041202120a02040204081c0206160c060e1204060806060a080402120a06141608061e04020412061e020408060406"
        "0c0e220e06040206040e0402061c020406080a020a020a02041e020c0c0a120c0e0a020c060a060e0c040e0412020a080408" "0a0c1212080612100e06060a0e0406020c0c0406060c0210020c06040e0604020c120424120c0c02040204080c0424061202"
        "0c0a060c18080606100c02120a140a020612040228060210020408120a0c06020a0804060c020a120806041404062406020a" "0618060e100612020a140a08060406020a020c040204080a060c120e0c10080610080402061218120a0c02040e0a06060612"
        "0c021c120e100c0e180c1606020a080402040e0c0604060e0402041e0602060a021e16020406080606100c0c06080402180c" "04060806060a02060c1c0e06040c08060c04060e060c0a0606080606040204080c040e120a02100614060a08041e240c0816"
        "0c02060c1006060212041a0408120a080a060e041416120c081c0c060608060c18100e040e0c060a0c14060408120c120a02" "04140a0e0406020a1812020414100e0a0e06040614060a06020c061e0a0806040608280204020c120406080a061212020c10"
        "080604060602340e0414100204060c02060c0c06040e0a06060e0a0e1008060c0408160602121606021206100e0a060c0206" "0408120c1002040e04080c0c1e1008040206160c080a0606060e06120a0c020a02041a040c080412080a0e100606080a0608"
        "060c0a140a08040c1a12040c12061e060806160c02040606020a020406060206161206120c080c060a0c0210020a020a1206" "1404020616060612060e0c10020606040e0c04021210240c060e1c020c060c060402101e0818061e0a021204060c08160206"
        "1612020a020a1e021c060e100614100206042004020406020c0406060c020604060806041404200a08100216020406080610" "0e0412080414060c0c060a020a020c1c0c1202120a080a30020406080a020a1e0224060a060212040608100e10060e041404"
        "06020a0c02060c0606040c0206040c0608040206120a06080c061602060c12040e060414061008040816080c0606100c121e" "08040204061a040e18160602060a060e06060c0a06020c0a0c0812120a060810060608101404020a020a0c0608060a140a12"
        "1a04061e020408060c0c1204081606020c2206120c06021c0e100e040e0c04060602240406140c1806160210120c0c120206" "060604060e040216080c060a06080c120c060a02160e06060412061416020c18041212021602040c080c0a0e040212102606"
        "06060c0a060c080604060e1e060a081606080c0a020a02060a020a0c12140604081606061e060e060c0c060a020a1e021008" "04020612040206041a0408060a0204060804061e0c02060604141608040204480804081602040e0a020414060a1206141006"
        "080604140c160204020c0a12021606121e020a0e0a081032060a080a0c06120216060204060806060a12021602100e0a0602" "0c0a14040e0604240204060c02040e0c060406020604140a020a060c02180c0c0606041802041802060406081006020a0c0e"
        "0622060e0604021e160804060804021c0206041a12160206100602100c020c0406060e0a06080c0412020a081006061e020a" "12020a0804080c1828020c0a060c020c04020406120e0c06040e1e04080a08060a1208040e1006080406020a020c04020406"
        "08040620180a08120a02060a020412060c021002160606081204120c08060414061e160c020612043e04020c060a020c0c1c" "02040e16060206060a0e04020a06080a0e0a06020c1612080a120c020c040c020a02061206062206020c0406121202100606"
        "08060a12080a080a0204121a0c160204021606060e1006140a0c02122a041802060a0c02060a0804060c0c0804060c1e1406" "18060a0c020a140606040c0e0a120c08060c040e0a020c1e10020c06040204061a04120204060e360634021006060c1a0402"
        "061606020c0c060a12020c0c0a120c0608060a0608040204141806060a0e0a0216060e0a1a0412080c0c0a0c060810060806" "0616020a140a062c12060a0204060e041a04020c0a0804080c040c081608060a12060608060c0408120a0c060c0206040210"
        "0c0c0e0a0e060a0c020c060406020c041a0612060a0602120a08041a0a140610140c0a080a021006140a14041e0204081002" "120402060a120c0e120610140604080604060c080a020c060402060a02100c0e0a0608061c0206121e2202100c0212100608"
        "0a080a080a2c060604140402040e1c0806100e1e061e040e0a06060804120c0602160c08060c040e04060204121406102610" "02040602282a0e040602180a0602120a0c0210020610060804020a06080a021210080c120c060c0a0606120c0e04020a1406"
        "0c06101a04120204200a08060406060e06120402120a080a080a020406020a2a080c04061202100804020a0e0c0a1404080a" "260406020a140a0c060c1a0c04081c08040818060a0806100c080a0c081606020a02060a06060806040e1c08101208040614"
        "04120602181806060c0c040216020a06080c04141206040c180606360806041a240402041a0c0c040606080c0a020c101206" "08060c120a023604020a1e0c080408100e0c0604060c0602040e0c040e061806060a0c0c1412060610080406140420040e0a"
        "02060c100204060c020a080604020a0e06060c1222080a061806020a0c021e0a0e0c0c100606021204061e0e040606020604" "060e0604080a0c06200a0816020a061808041e06020c100806040608100e060604020a0c02100e04020414120a020a060c1e"
        "08120c0a020606040c0c02040c1218020a06081008060c0a0e060c060604021804060806040204060e04080a18180c02060c" "161e0206120a0606080402060a080a060810060e060418080a020c06042402160608060a08060c0a0e0a06120c020c041a0a"
        "0e101208120c0c06100e180a0c081606020a3c06020408100e0a0618060c1218021e04020c060a02040e0610020a08161406" "04200612040204020408340e160216140a080a0206040e0406140406020c0c060c10020c0a080406021c0c080a0c02040e1c"
        "080604020406020c3a060e0a02061c20041e080604060c0c020406060e10081e04020a080604061a040c020a120c0c120204" "0c080c0a140408100c080610080a0c0e0604080c041406280810062402060406021612020a06240e0c041208040e0a020a08"
        "040212100c0e0a0e06062a0a0606140a080c040c12020a0e120a120806040e060a1e0e0606040c2604020406080c0a061206" "320604060c080a200616020a0c120206041e080606120a02040c140a08180a0206160602120a0c021e120c1c020604060e06"
        "0c0a08040c1a0a080610020a120e0604060e100206040c14041404060c02240406020a021608060a0c0c120e18240414180a" "06021c0612080406080604020c1c120e100e120a080604060608160c020a120602120a020c0a1220060406060806060a1406"
        "0c0a080a0e060a0e04021612020a020414040222020c060a020a12060e0c0c160806100608040c0608042406061418060c12" "0a020a1a06100806041812080c0c0a120c0218040c120c0e0a0204180c0e0a06020604061a04060602160812041208041802"
        "0c0c04023402120604060c02060c0a080402180a020a020c061228061410020c060a0c0204060e0c0c160608040210120c02" "0610060206040c1e081002120a18020618040216021002060c041208040e0412180602060a020a26060a0e06061804020c10"
        "0e100c02060a1a04020c06040c080c0a12060e1c02060a02040e22020616020a0e040210080a06080a08040602100606121e" "0e06041e020a0e04140a08040812040e060418060612120224060a0e0c0406021e060402061c1404140c1810120c0e06040c"
        "200c060a080a061202100e0616060c021204081e0c040c020a261602040e060c180402040e0c0a021006140414160c020402" "0c1618060602060406020a0c0c06020610080604120c0c0e040c06080612060a0c0e0604081606021c1202120a060e0a020a"
        "0e060a0216060806100c081602040e120c0618060a020c16120614060a0e0402060c160e0c04060816020a0c082802060a08" "042a1404200c0a060c0c020a08060408041a1204081c0612060c020a06060e0a0c0e1806041416021204060c0210120e0606"
        "04060812040e1e0412080a0204080c040c12020c0a021008041e02061c020a02120a0e041a0612041406040812040c1a1804" "141602121602040c0206060604060e04180c0612020c1c0e04060816060c12080414060406021206040c0c081c06080a0218"
        "0c0a18080a140c060c0c040e0c182212080a0612080408100e06040618020604060210060614180402040e041202060c040e" "04021210060602101406061e04080618100606080c1e04121208041a0a0216080a0e060412080c1c0206040c061806080a14"
        "10081e060604020a0e060a20161202040204081608120c1c02100c120e0a120c06200a0e060a020a020616020406080a060e" "06040c1e1806060806040204060806061612080402120604021012140a06061e020c1c060606020c0a0812120408120a021c"
        "020a0e04021e0c161a0a08060a08100e06060a0e0604020a0c02060a0804020a1a1606020c12041a04080a060e0a0212060a" "140606041802040806100e101202040c020a02060c0a0606140604062604060c0e040c080a0c0c0804060e0a060c020a1202"
        "120a080a020c040e1c02100212060a0608100e1e0a14060a18021c020c100608240408040e0c0a080c04060804060e160806" "04020a06140a080606161202100614041a040e160e040c06080406061a0a021212040210021204060804060c0206061c2604"
        "08101a04020a0c020a08060a0c020a0218041e1a060612060616020a121a04120806060c10060810060810022a3a08040602" "0408100614040c0c060c020a020616020a0608060a0e06060412080a08100e0a020a020c0604140a0834080a06020a080a06"
        "06080a02160204060e0402180c041a1204060e1e06040602160804060216060810060e040612080c060c181e100822081606" "0e0a120e040c0804240606020a02041406060a0c06022808061c06020c1204180e06060a140a0e100e10060824040c0c060c"
        "320c0604060608060a020a02120a0e100806041404020a060e120a260a12020a020c0402040e060a08280614040c08062208" "16080c0a02102a0c081608160806220206040e061002160608181606020c04060e04081804060602161406040e0406060806"
        "0a060806100e060616061820061206120a081e1206100c060c0206040c0806160806040e0a12140a020604021c12020a0606" "060e28180204080c0414042012100624080604060e04061a060a0e120a06060e0a06060e0618040e16080c0a080c120a1208"
        "180a080418061206020a1e020a02040228021c08060612060a0e04121e12020c1e061e04120c02040e060a0608060a0c0206" "0c0a0212041404060e06061606060812120a020a020604060c12020a080412020606060a080a06120c080c0604060e10020c"
        "040626060610141c140a06060e041a040e0a120e1c02040e10021c0608062208041202100806280812041e060c021e060a0e" "280e0a020c0a08040806061c02040c0e10081e1012020a120620041206020c0a1202060a0e121c0608100204140a08120a02"
        "0a0804060c061404020604140a1a120a021206100e041a040e0a0c0e0606040e0a021e1216021002040806061002060c0a08" "0c040e0406140a0c02060604020a021e100c14120406020408100e1216060216060612020a2408040614040c060e04021c18"
        "0804060c1e122016082406040c020c0406140a121208060418080a0e0604080c1002100608100c0e0a1e0e040c080c060a02" "0c1c060c0c140a020a0e06061e04080c04020a0e041a120c0a0608040c061812080a020c040c0c0602160204020c100e0a02"
        "10122004061416080a020a0602040e0618040804060c0c08060a0c080a020a0c060c0c141c140a0e0a080a0602040e06060c" "060c0a0e0a0e10080a1a040206040e04060c08061e120c060c100c0c021c060e0a24020406080c1612021e121614120a2606"
        "040218040606020a060e0a0804180e100e1606140a0e040c0c02100806061204060e1606022a10020a06020406080a14101e" "080a080a021e0606240a081006020c1c020406120c06080a0204320414041e0804060c0218040812060406080a0204022812"
        "241e1e08100e060c1c021602040c1e0c0602040e0a0212160c12020a1220060402060a140c0a060c140c060402100210060e" "040210020610060804081612080c040806181606020c1e060a0c06021606020c0616080c16020a06120c02060c1206041416"
        "080c18100e0a1e120206040e0a020c0a0c0602100c02060c0a020a06020c0c10140a0c081e0a0e0406080604141218040c08" "04021806180a020406020606060418020a0c02060a08060a1202060414180a0c020c061804240e1008160608040206161410"
        "0c12020c1006060c060c02060c0a0810080610080c040606140c0c040614040c020a02061e16060204260a02040216021002" "060a140618040c0e0c04260a1e06020c0c04061e0e0408122404061404020c0a02060a0c060c08060618041e1406240a020c"
        "06040806040c08060c04060e04140c04061202041202100c1e0606082808300610120e0c061204140a02060a081e040c1406" "0c06062206061206080a0c06080a02041806081606020c060a0c0618060e0c240418020a080a060e0a2004080a0c1a120406"
        "140414061006021e0c060a02060a0c080402060a0c1a160806040e06061e04060e04021c0206160804121212020c0604140a" "06060e0a0c020c1e220c080604020a02100c020a08121806040c0e0408040e04060614060408"
)


def _read_case():
    """Fetch the raw input bytes and the output stem, if file based.

    The grader drops one ``<id>.in`` file into the input directory and
    expects ``<id>.out`` in the output directory; the directories come
    from the environment when set and fall back to /input and /output.
    With no input file present the bytes are read from stdin instead
    and the stem is None, which later routes the answer to stdout.
    """
    source_dir = (
        os.environ.get("MAKEFUN_INPUT_DIR")
        or os.environ.get("INPUT_DIR")
        or "/input"
    )
    try:
        entries = sorted(name for name in os.listdir(source_dir) if name.endswith(".in"))
    except OSError:
        entries = []
    if not entries:
        return sys.stdin.buffer.read(), None
    with open(os.path.join(source_dir, entries[0]), "rb") as stream:
        return stream.read(), entries[0][:-3]


def _emit(rendered_text, stem):
    """Write the answer to ``<stem>.out``, or to stdout if stem is None.

    A failure to create the output file also falls back to stdout, so
    the computed answer is never simply lost.
    """
    if stem is not None:
        target_dir = (
            os.environ.get("MAKEFUN_OUTPUT_DIR")
            or os.environ.get("OUTPUT_DIR")
            or "/output"
        )
        try:
            os.makedirs(target_dir, exist_ok=True)
            with open(os.path.join(target_dir, stem + ".out"), "w") as stream:
                stream.write(rendered_text)
            return
        except OSError:
            pass
    sys.stdout.write(rendered_text)


def deterministic_prime(candidate):
    """Exact primality for candidate < 2**64 (Miller-Rabin, fixed bases)."""
    if candidate < 2:
        return False
    if candidate % 2 == 0:
        return candidate == 2
    witnesses = _WITNESSES_64
    for bound, tier in _WITNESSES:
        if candidate < bound:
            witnesses = tier
            break
    # Write candidate - 1 as odd_part * 2**twos.
    odd_part = candidate - 1
    twos = (odd_part & -odd_part).bit_length() - 1
    odd_part >>= twos
    for witness in witnesses:
        base = witness % candidate if witness >= candidate else witness
        if base == 0:
            continue
        residue = pow(base, odd_part, candidate)
        if residue == 1 or residue == candidate - 1:
            continue
        for _ in range(twos - 1):
            residue = residue * residue % candidate
            if residue == candidate - 1:
                break
        else:
            return False
    return True


def peel_small_primes(value, sink):
    """Move every prime factor <= 1000 of value into sink; return the rest."""
    shared = gcd(value, _PEEL_PRODUCT)
    if shared == 1:
        return value
    for prime in _PEEL_PRIMES:
        if prime * prime > shared:
            break
        if shared % prime:
            continue
        while value % prime == 0:
            value //= prime
            sink.append(prime)
        while shared % prime == 0:
            shared //= prime
        if shared == 1:
            return value
    if shared > 1:
        # The leftover of `shared` must itself be prime: all of its prime
        # factors are <= 1000, and a composite leftover would still have
        # had a factor at or below its square root for the loop to take.
        while value % shared == 0:
            value //= shared
            sink.append(shared)
    return value


def pm1_packed(members):
    """Pollard p-1 over a pack of (slot, value) pairs, stage 2 included.

    Returns (splits, unsplit): splits maps a slot to one proper factor
    of its value, unsplit lists the pairs p-1 could not crack.  Every
    power is taken modulo the product of the values still in the pack;
    reducing that power modulo one member gives the member's own p-1
    sequence, so a single exponentiation serves the whole pack, and
    the modulus is rebuilt smaller whenever a member splits off.
    """
    values = [value for _, value in members]
    pack_modulus = prod(values)
    splits = {}
    still_in = list(range(len(members)))

    def harvest(common):
        """Record any splits a gcd exposes; True when the pack shrank."""
        nonlocal still_in, pack_modulus
        survivors = []
        for position in still_in:
            member = values[position]
            piece = gcd(common, member)
            if 1 < piece < member:
                splits[members[position][0]] = piece
            else:
                survivors.append(position)
        if len(survivors) == len(still_in):
            return False
        still_in = survivors
        if still_in:
            pack_modulus = prod(values[position] for position in still_in)
        return True

    # Stage 1 in four cumulative steps, checking for splits between
    # steps so finished members stop inflating the modulus.
    base = 2
    for step in _STAGE1_STEPS:
        base = pow(base, step, pack_modulus)
        common = gcd(base - 1, pack_modulus)
        if common > 1 and harvest(common):
            if not still_in:
                return splits, []
            base %= pack_modulus

    # Stage 2: visit A**q for each prime q in (2000, 74941].  Moving
    # from one prime to the next multiplies by A**gap, and the handful
    # of distinct gaps means those multipliers can be tabulated once.
    # The (A**q - 1) terms are multiplied together 256 primes at a
    # time, with one gcd per block to localise any split.
    gaps = _GAP_BYTES
    widest = max(gaps)

    def gap_multipliers():
        table = [1] * (widest + 1)
        for gap in set(gaps):
            table[gap] = pow(base, gap, pack_modulus)
        return table

    multipliers = gap_multipliers()
    current = pow(base, 2003, pack_modulus)
    block_product = current - 1
    offset = 0
    while offset < len(gaps):
        block = gaps[offset : offset + 256]
        offset += 256
        for first_gap, second_gap in zip(block[::2], block[1::2]):
            current = current * multipliers[first_gap] % pack_modulus
            term = current - 1
            current = current * multipliers[second_gap] % pack_modulus
            block_product = block_product * term * (current - 1) % pack_modulus
        common = gcd(block_product, pack_modulus)
        block_product = 1
        if common > 1 and harvest(common):
            if not still_in:
                break
            base %= pack_modulus
            current %= pack_modulus
            multipliers = gap_multipliers()
    return splits, [members[position] for position in still_in]


def packed_rho(values):
    """One proper factor per composite in values, via packed Brent rho.

    A single Brent sequence (y -> y*y + 1, starting at 2) runs modulo
    the product of the values; modulo any one value it is that value's
    own sequence.  Differences against the block anchor are multiplied
    together (reduced every two steps) and tested with one gcd per
    128 steps.  Members split off as their factors surface and the
    modulus shrinks to the survivors' product, which the running
    sequence simply reduces into.  The result list parallels values;
    a None entry means this polynomial never split that value and the
    caller should retry it on its own.
    """
    answers = [None] * len(values)
    waiting = list(range(len(values)))
    modulus = prod(values)
    walker = 2
    block = 1
    while waiting and block <= 524288:
        anchor = walker
        # Advance the walker by `block` steps, unrolled eight at a time.
        for _ in range(block // 8):
            walker = (walker * walker + 1) % modulus
            walker = (walker * walker + 1) % modulus
            walker = (walker * walker + 1) % modulus
            walker = (walker * walker + 1) % modulus
            walker = (walker * walker + 1) % modulus
            walker = (walker * walker + 1) % modulus
            walker = (walker * walker + 1) % modulus
            walker = (walker * walker + 1) % modulus
        for _ in range(block % 8):
            walker = (walker * walker + 1) % modulus
        scanned = 0
        while scanned < block and waiting:
            batch_start = walker
            batch_product = 1
            batch_len = 128 if block - scanned > 128 else block - scanned
            step = 0
            while step + 2 <= batch_len:
                walker = (walker * walker + 1) % modulus
                gap = anchor - walker
                walker = (walker * walker + 1) % modulus
                batch_product = batch_product * gap * (anchor - walker) % modulus
                step += 2
            if step < batch_len:
                walker = (walker * walker + 1) % modulus
                batch_product = batch_product * (anchor - walker) % modulus
            common = gcd(batch_product, modulus)
            scanned += 128
            if common <= 1:
                continue
            survivors = []
            for position in waiting:
                member = values[position]
                piece = gcd(common, member)
                if piece == 1:
                    survivors.append(position)
                elif piece < member:
                    answers[position] = piece
                else:
                    # The whole member divides the batch product, so its
                    # factors were met at separate steps of this batch;
                    # replay the batch modulo the member alone to pull
                    # one proper factor out.
                    replay = batch_start % member
                    replay_anchor = anchor % member
                    for _ in range(batch_len):
                        replay = (replay * replay + 1) % member
                        piece = gcd(replay_anchor - replay, member)
                        if 1 < piece < member:
                            answers[position] = piece
                            break
                        if piece == member:
                            break
            waiting = survivors
            if waiting:
                modulus = prod(values[position] for position in waiting)
                anchor %= modulus
                walker %= modulus
        block <<= 1
    return answers


def solo_rho(number):
    """Plain Brent rho on a single composite, fresh polynomial on failure.

    This is only the safety net for a value the packed run could not
    split, so it favours obvious correctness over speed; stepping the
    polynomial constant c = 1, 2, 3, ... makes it terminate in
    practice for every composite in range.
    """
    constant = 1
    while True:
        walker = 2
        block = 1
        common = 1
        anchor = batch_start = 0
        while common == 1 and block <= 524288:
            anchor = walker
            for _ in range(block):
                walker = (walker * walker + constant) % number
            scanned = 0
            while scanned < block and common == 1:
                batch_start = walker
                batch_product = 1
                batch_len = 128 if block - scanned > 128 else block - scanned
                for _ in range(batch_len):
                    walker = (walker * walker + constant) % number
                    batch_product = batch_product * (anchor - walker) % number
                common = gcd(batch_product, number)
                scanned += 128
            block <<= 1
        if common == number:
            # Both factors landed in one batch; walk it again step by
            # step until a single step exposes a proper divisor.
            while True:
                batch_start = (batch_start * batch_start + constant) % number
                common = gcd(anchor - batch_start, number)
                if common > 1:
                    break
        if 1 < common < number:
            return common
        constant += 1


def factor_batch(numbers):
    """Sorted prime-factor list for every entry of numbers, in order."""
    # Collapse duplicates first; each distinct value gets one slot.
    slot_lookup = {}
    distinct = []
    for number in numbers:
        if number not in slot_lookup:
            slot_lookup[number] = len(distinct)
            distinct.append(number)
    collected = [[] for _ in distinct]
    # Work queue of (slot, composite, fresh) triples.  `fresh` marks a
    # remainder straight from the opening peel, as opposed to a piece
    # split off later; only fresh remainders are offered to p-1.
    queue = []

    def triage(slot, piece, fresh=False):
        root = isqrt(piece)
        if root * root == piece:
            triage(slot, root)
            triage(slot, root)
        elif deterministic_prime(piece):
            collected[slot].append(piece)
        else:
            queue.append((slot, piece, fresh))

    for slot, number in enumerate(distinct):
        if number > 1:
            remainder = peel_small_primes(number, collected[slot])
            if remainder > 1:
                triage(slot, remainder, fresh=True)

    while queue:
        # Biggest composites first, so packs mix hard members together
        # and the packed modulus stays usefully large.
        queue.sort(key=lambda entry: entry[1], reverse=True)
        this_round, queue = queue, []
        # p-1 earns its keep only on fresh composites of at least 50
        # bits: below that rho is already cheap, and a piece split off
        # a number p-1 has tried cannot reveal a smooth factor that
        # the original attempt would have missed.
        pm1_candidates = []
        rho_queue = []
        for entry in this_round:
            if entry[2] and entry[1].bit_length() >= 50:
                pm1_candidates.append(entry)
            else:
                rho_queue.append(entry)
        for start in range(0, len(pm1_candidates), 5):
            pack = [
                (slot, value)
                for slot, value, _ in pm1_candidates[start : start + 5]
            ]
            splits, unsplit = pm1_packed(pack)
            for slot, value in pack:
                if slot in splits:
                    piece = splits[slot]
                    triage(slot, piece)
                    triage(slot, value // piece)
            rho_queue.extend((slot, value, False) for slot, value in unsplit)
        rho_queue.sort(key=lambda entry: entry[1], reverse=True)
        for start in range(0, len(rho_queue), 5):
            pack = rho_queue[start : start + 5]
            pieces = packed_rho([value for _, value, _ in pack])
            for (slot, value, _), piece in zip(pack, pieces):
                if piece is None:
                    piece = solo_rho(value)
                triage(slot, piece)
                triage(slot, value // piece)

    for per_slot in collected:
        per_slot.sort()
    return [collected[slot_lookup[number]] for number in numbers]


def run():
    raw, stem = _read_case()
    tokens = list(map(int, raw.split()))
    wanted = tokens[1 : 1 + tokens[0]] if tokens else []
    rendered = "".join(
        " ".join(map(str, factors)) + "\n" for factors in factor_batch(wanted)
    )
    _emit(rendered, stem)


if __name__ == "__main__":
    run()
