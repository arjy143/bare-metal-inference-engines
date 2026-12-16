#!/usr/bin/env python3
"""Minimal SPIR-V module builder (stdlib only).

Builds compute-shader modules programmatically: types and constants are
de-duplicated, ids allocated automatically, and helpers emit structured
control flow. Only the subset of SPIR-V the IK GPU kernels need is covered.
"""
import struct

OP = dict(
    Nop=0, Source=3, Name=5, MemberName=6, Extension=10, ExtInstImport=11, ExtInst=12,
    MemoryModel=14, EntryPoint=15, ExecutionMode=16, Capability=17,
    TypeVoid=19, TypeBool=20, TypeInt=21, TypeFloat=22, TypeVector=23, TypeArray=28,
    TypeRuntimeArray=29, TypeStruct=30, TypePointer=32, TypeFunction=33,
    ConstantTrue=41, ConstantFalse=42, Constant=43, ConstantComposite=44,
    Function=54, FunctionParameter=55, FunctionEnd=56, Variable=59, Load=61, Store=62,
    AccessChain=65, Decorate=71, MemberDecorate=72, CompositeConstruct=80, CompositeExtract=81,
    ConvertFToU=109, ConvertFToS=110, ConvertSToF=111, ConvertUToF=112, UConvert=113, SConvert=114,
    FConvert=115, Bitcast=124, SNegate=126, FNegate=127, IAdd=128, FAdd=129, ISub=130, FSub=131,
    IMul=132, FMul=133, UDiv=134, SDiv=135, FDiv=136, UMod=137, Dot=148,
    LogicalOr=166, LogicalAnd=167, LogicalNot=168, Select=169,
    IEqual=170, INotEqual=171, UGreaterThan=172, SGreaterThan=173, UGreaterThanEqual=174,
    SGreaterThanEqual=175, ULessThan=176, SLessThan=177, ULessThanEqual=178, SLessThanEqual=179,
    FOrdLessThan=184, FOrdGreaterThan=186,
    ShiftRightLogical=194, ShiftRightArithmetic=195, ShiftLeftLogical=196, BitwiseOr=197,
    BitwiseXor=198, BitwiseAnd=199, Not=200, BitFieldUExtract=203,
    ControlBarrier=224, MemoryBarrier=225,
    Phi=245, LoopMerge=246, SelectionMerge=247, Label=248, Branch=249, BranchConditional=250,
    Return=253, GroupNonUniformFAdd=350,
)
# opcodes whose result id is not preceded by a result type
NO_RESULT_TYPE = {OP[k] for k in ("TypeVoid", "TypeBool", "TypeInt", "TypeFloat", "TypeVector", "TypeArray",
                                  "TypeRuntimeArray", "TypeStruct", "TypePointer", "TypeFunction", "Label",
                                  "ExtInstImport")}

# enumerants
SC = dict(UniformConstant=0, Input=1, Uniform=2, Output=3, Workgroup=4, Private=6, Function=7, PushConstant=9,
          StorageBuffer=12)
DEC = dict(Block=2, ArrayStride=6, BuiltIn=11, NonWritable=24, Restrict=19, Binding=33, DescriptorSet=34, Offset=35)
BUILTIN = dict(WorkgroupId=26, LocalInvocationId=27, GlobalInvocationId=28, LocalInvocationIndex=29)
CAP = dict(Shader=1, Float16=9, Int16=22, Int8=39, GroupNonUniform=61, GroupNonUniformArithmetic=63,
           StorageBuffer8BitAccess=4448)
GLSL = dict(FAbs=4, Floor=8, Exp=27, InverseSqrt=32, FMin=37, UMin=38, FMax=40, UMax=41, Fma=50)
SCOPE_DEVICE, SCOPE_WORKGROUP, SCOPE_SUBGROUP = 1, 2, 3
SEM_ACQREL_WG = 0x8 | 0x100


def _str_words(s):
    b = s.encode() + b"\0"
    b += b"\0" * ((4 - len(b) % 4) % 4)
    return list(struct.unpack("<%dI" % (len(b) // 4), b))


class Module:
    def __init__(self):
        self.next_id = 1
        self.caps, self.exts, self.imports, self.entry, self.modes = [], [], [], [], []
        self.names, self.annots, self.globals, self.code = [], [], [], []
        self._types, self._consts = {}, {}
        self.fn_vars = []
        self.glsl = None

    def id(self):
        i = self.next_id
        self.next_id += 1
        return i

    @staticmethod
    def _ins(op, words):
        return [((len(words) + 1) << 16) | op] + list(words)

    def emit(self, section, op, *operands, rtype=None, result=False):
        words = []
        rid = None
        if result:
            rid = self.id()
            if op not in NO_RESULT_TYPE:
                words.append(rtype)
            words.append(rid)
        words += operands
        section.extend(self._ins(op, words))
        return rid

    # ---- types / constants ----
    def _type(self, key, op, *operands):
        if key not in self._types:
            self._types[key] = self.emit(self.globals, op, *operands, result=True)
        return self._types[key]

    def void(self): return self._type(("void",), OP["TypeVoid"])
    def bool(self): return self._type(("bool",), OP["TypeBool"])
    def uint(self): return self._type(("uint",), OP["TypeInt"], 32, 0)
    def int(self): return self._type(("int",), OP["TypeInt"], 32, 1)
    def float(self): return self._type(("float",), OP["TypeFloat"], 32)
    def vec(self, t, n): return self._type(("vec", t, n), OP["TypeVector"], t, n)
    def ptr(self, sc, t): return self._type(("ptr", sc, t), OP["TypePointer"], SC[sc], t)
    def fn_type(self, ret): return self._type(("fn", ret), OP["TypeFunction"], ret)

    def array(self, t, n):
        return self._type(("arr", t, n), OP["TypeArray"], t, self.cu(n))

    def rt_array(self, t, stride, tag):
        key = ("rtarr", t, stride, tag)
        if key not in self._types:
            i = self._type(key, OP["TypeRuntimeArray"], t)
            self.decorate(i, "ArrayStride", stride)
        return self._types[key]

    def struct(self, members, tag, block=True, offsets=None):
        key = ("struct", tuple(members), tag)
        if key not in self._types:
            i = self._type(key, OP["TypeStruct"], *members)
            if block:
                self.decorate(i, "Block")
            for k in range(len(members)):
                self.emit(self.annots, OP["MemberDecorate"], i, k, DEC["Offset"], offsets[k] if offsets else 0)
        return self._types[key]

    def cu(self, v):
        key = ("cu", v)
        if key not in self._consts:
            self._consts[key] = self.emit(self.globals, OP["Constant"], v & 0xFFFFFFFF, rtype=self.uint(), result=True)
        return self._consts[key]

    def cf(self, v):
        bits = struct.unpack("<I", struct.pack("<f", v))[0]
        key = ("cf", bits)
        if key not in self._consts:
            self._consts[key] = self.emit(self.globals, OP["Constant"], bits, rtype=self.float(), result=True)
        return self._consts[key]

    def decorate(self, i, dec, *lits):
        self.emit(self.annots, OP["Decorate"], i, DEC[dec], *lits)

    # ---- globals ----
    def var(self, sc, ptr_type):
        return self.emit(self.globals, OP["Variable"], SC[sc], rtype=ptr_type, result=True)

    def ssbo(self, elem, stride, binding, tag, readonly=False):
        arr = self.rt_array(elem, stride, tag)
        st = self.struct([arr], tag)
        v = self.var("StorageBuffer", self.ptr("StorageBuffer", st))
        self.decorate(v, "DescriptorSet", 0)
        self.decorate(v, "Binding", binding)
        if readonly:
            self.decorate(v, "NonWritable")
        return v

    def builtin(self, name, t):
        v = self.var("Input", self.ptr("Input", t))
        self.decorate(v, "BuiltIn", BUILTIN[name])
        return v

    # ---- instructions in the current function ----
    def op(self, name, rtype, *args):
        return self.emit(self.code, OP[name], *args, rtype=rtype, result=True)

    def stmt(self, name, *args):
        self.emit(self.code, OP[name], *args)

    def label(self, lid=None):
        lid = lid or self.id()
        self.code.extend(self._ins(OP["Label"], [lid]))
        return lid

    def ext(self, fn, rtype, *args):
        return self.op("ExtInst", rtype, self.glsl, GLSL[fn], *args)

    # convenience arithmetic
    def iadd(self, a, b): return self.op("IAdd", self.uint(), a, b)
    def imul(self, a, b): return self.op("IMul", self.uint(), a, b)
    def shr(self, a, b): return self.op("ShiftRightLogical", self.uint(), a, b)
    def band(self, a, b): return self.op("BitwiseAnd", self.uint(), a, b)
    def u2f(self, a): return self.op("ConvertUToF", self.float(), a)
    def fadd(self, a, b): return self.op("FAdd", self.float(), a, b)
    def fsub(self, a, b): return self.op("FSub", self.float(), a, b)
    def fmul(self, a, b): return self.op("FMul", self.float(), a, b)
    def fma(self, a, b, c): return self.ext("Fma", self.float(), a, b, c)
    def ult(self, a, b): return self.op("ULessThan", self.bool(), a, b)
    def umin(self, a, b): return self.ext("UMin", self.uint(), a, b)
    def bitcast_f(self, a): return self.op("Bitcast", self.float(), a)

    def load(self, t, p): return self.op("Load", t, p)
    def store(self, p, v): self.stmt("Store", p, v)

    def chain(self, ptr_t, base, *idx):
        return self.op("AccessChain", ptr_t, base, *idx)

    def fvar(self, t):
        """Function-scope variable (hoisted to the entry block)."""
        v = self.id()
        self.fn_vars.append((v, self.ptr("Function", t)))
        return v

    # structured control flow
    def loop(self, cond_fn, body_fn, cont_fn):
        header, check, body, cont, merge = self.id(), self.id(), self.id(), self.id(), self.id()
        self.stmt("Branch", header)
        self.label(header)
        self.stmt("LoopMerge", merge, cont, 0)
        self.stmt("Branch", check)
        self.label(check)
        c = cond_fn()
        self.stmt("BranchConditional", c, body, merge)
        self.label(body)
        body_fn()
        self.stmt("Branch", cont)
        self.label(cont)
        cont_fn()
        self.stmt("Branch", header)
        self.label(merge)

    def if_(self, cond, then_fn):
        then, merge = self.id(), self.id()
        self.stmt("SelectionMerge", merge, 0)
        self.stmt("BranchConditional", cond, then, merge)
        self.label(then)
        then_fn()
        self.stmt("Branch", merge)
        self.label(merge)

    def barrier(self):
        self.stmt("ControlBarrier", self.cu(SCOPE_WORKGROUP), self.cu(SCOPE_WORKGROUP), self.cu(SEM_ACQREL_WG))

    # ---- assembly ----
    def compute_main(self, name, local_size, interface, body_fn, caps=("Shader",)):
        for c in caps:
            self.caps.extend(self._ins(OP["Capability"], [CAP[c]]))
        self.glsl = self.id()
        self.imports.extend(self._ins(OP["ExtInstImport"], [self.glsl] + _str_words("GLSL.std.450")))
        void = self.void()
        fnt = self.fn_type(void)
        main = self.id()
        entry_label = self.id()
        body_fn()  # fills self.code (starting after the entry label + variables)
        func = self._ins(OP["Function"], [void, main, 0, fnt]) + self._ins(OP["Label"], [entry_label])
        for v, pt in self.fn_vars:
            func += self._ins(OP["Variable"], [pt, v, SC["Function"]])
        func += self.code + self._ins(OP["Return"], []) + self._ins(OP["FunctionEnd"], [])
        self.entry = self._ins(OP["EntryPoint"], [5, main] + _str_words(name) + list(interface))
        self.modes = self._ins(OP["ExecutionMode"], [main, 17] + list(local_size))
        self.mem = self._ins(OP["MemoryModel"], [0, 1])
        self.func = func

    def words(self):
        body = (self.caps + self.exts + self.imports + self.mem + self.entry + self.modes + self.names +
                self.annots + self.globals + self.func)
        return [0x07230203, 0x00010300, 0, self.next_id, 0] + body
