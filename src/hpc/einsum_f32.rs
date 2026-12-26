//! Einstein summation over f32 arrays, rounded to f32 once: [`Einsum`].
//!
//! Every operand becomes a strided view over one common list of axes: a
//! repeated label adds its strides (the diagonal), a transpose reorders them, a
//! missing or size-1 axis is broadcast. None of these copies.
//!
//! Operands are contracted left to right. An axis is summed as soon as no later
//! operand and not the output needs it. A contraction runs on the kernel of
//! [`gemm_f32_wide`](crate::hpc::gemm_f32_wide::gemm_f32_wide), an element-wise
//! product on a plain loop.
//!
//! The arithmetic is f64 throughout and narrows to f32 at the end:
//!
//! - for two operands, where every summed axis runs along both, each product is
//!   exact and only the additions round, as in a matrix product;
//! - with more operands, or an axis to sum in one operand alone, there are f64
//!   intermediate results, and products with them round at f64 precision.
//!
//! The equation syntax and the left-to-right order follow the `burn-einsum`
//! crate of Burn.

use core::fmt;

use super::gemm_f32_wide::{product, Element, Scratch};
use crate::{ArrayD, ArrayView, ArrayViewD, ArrayViewMut, ArrayViewMutD, Axis, Ix2, IxDyn, Zip};

/// The label of an ellipsis; named labels are ASCII letters.
const ELLIPSIS: u8 = b'.';

/// A parsed equation, for example `"bhqd,bhkd->bhqk"`.
///
/// Labels are `A`-`Z` and `a`-`z`, `...` stands for any number of axes, and
/// ASCII spaces are ignored. Without `->` the output is the ellipsis followed by
/// the labels that occur once, in ASCII order.
///
/// # Example
///
/// ```
/// use ndarray::{arr1, arr2};
/// use ndarray::simd::Einsum;
///
/// let a = arr2(&[[1.0f32, 2.0], [3.0, 4.0]]).into_dyn();
/// let x = arr1(&[10.0f32, 1.0]).into_dyn();
/// let eval = |eq: &str, ops: &[_]| Einsum::parse(eq).unwrap().eval(ops).unwrap();
/// assert_eq!(eval("ij,j->i", &[a.view(), x.view()]), arr1(&[12.0f32, 34.0]).into_dyn());
/// assert_eq!(eval("ij->ji", &[a.view()]), a.t());
/// assert_eq!(eval("ii", &[a.view()]).sum(), 5.0);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Einsum {
    inputs: Vec<Vec<u8>>,
    output: Vec<u8>,
}

/// Why an equation, or operands for it, are refused.
///
/// ```
/// use ndarray::simd::{Einsum, EinsumError};
/// let e = Einsum::parse("i,i->").unwrap();
/// let sizes = EinsumError::Size { operand: 1, sizes: [2, 3] };
/// assert_eq!(e.output_shape(&[&[2], &[3]]), Err(sizes));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EinsumError {
    /// Not a letter, a space or a separator, at this byte.
    Character {
        /// Byte offset in the equation.
        at: usize,
    },
    /// Dots at this byte that are not one `...`, or a second `...` in a term.
    Ellipsis {
        /// Byte offset in the equation.
        at: usize,
    },
    /// An output label that no input has.
    UnknownOutput(char),
    /// An output label that occurs twice.
    RepeatedOutput(char),
    /// The inputs have an ellipsis, the output has none.
    DroppedEllipsis,
    /// The equation has this many terms.
    Operands {
        /// Terms in the equation.
        terms: usize,
        /// Operands given.
        given: usize,
    },
    /// The rank of this operand does not fit its term.
    Rank {
        /// Position of the operand.
        operand: usize,
    },
    /// Two sizes for one axis, neither of them 1; or, for a label repeated in
    /// one term, any two different sizes.
    Size {
        /// Position of the operand with the second size.
        operand: usize,
        /// The sizes.
        sizes: [usize; 2],
    },
}

impl fmt::Display for EinsumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Character { at } => write!(f, "einsum: unexpected character at byte {at}"),
            Self::Ellipsis { at } => write!(f, "einsum: dots at byte {at} are not a single `...`"),
            Self::UnknownOutput(l) => write!(f, "einsum: output label {l} is in no input"),
            Self::RepeatedOutput(l) => write!(f, "einsum: output label {l} occurs twice"),
            Self::DroppedEllipsis => write!(f, "einsum: the output drops the ellipsis of the inputs"),
            Self::Operands { terms, given } => write!(f, "einsum: {terms} terms but {given} operands"),
            Self::Rank { operand } => write!(f, "einsum: the rank of operand {operand} does not fit its term"),
            Self::Size { operand, sizes: [a, b] } => {
                write!(f, "einsum: operand {operand} has size {b} for an axis of size {a}")
            }
        }
    }
}

impl std::error::Error for EinsumError {}

/// The equation's axes for given shapes: output axes first, in output order.
struct Bound {
    /// For each operand, the axis of each of its dimensions.
    axes: Vec<Vec<usize>>,
    sizes: Vec<usize>,
    /// How many axes the output has.
    kept: usize,
}

impl Einsum {
    /// Parse an equation.
    ///
    /// ```
    /// use ndarray::simd::{Einsum, EinsumError};
    /// assert!(Einsum::parse("...ij, ...jk -> ...ik").is_ok());
    /// assert_eq!(Einsum::parse("ij->k"), Err(EinsumError::UnknownOutput('k')));
    /// ```
    pub fn parse(equation: &str) -> Result<Self, EinsumError> {
        // With their positions, for the errors.
        let text: Vec<(usize, u8)> = equation
            .bytes()
            .enumerate()
            .filter(|c| c.1 != b' ')
            .collect();
        let arrow = text
            .windows(2)
            .position(|w| (w[0].1, w[1].1) == (b'-', b'>'));
        let (lhs, rhs) = match arrow {
            Some(i) => (&text[..i], Some(&text[i + 2..])),
            None => (&text[..], None),
        };
        let inputs = lhs
            .split(|c| c.1 == b',')
            .map(term)
            .collect::<Result<Vec<_>, _>>()?;
        let count = |l: u8| inputs.iter().flatten().filter(|&&x| x == l).count();
        let dots = count(ELLIPSIS) > 0;
        let output = match rhs {
            Some(r) => {
                let out = term(r)?;
                for (i, &l) in out.iter().enumerate().filter(|(_, &l)| l != ELLIPSIS) {
                    if count(l) == 0 {
                        return Err(EinsumError::UnknownOutput(l.into()));
                    }
                    if out[..i].contains(&l) {
                        return Err(EinsumError::RepeatedOutput(l.into()));
                    }
                }
                if dots && !out.contains(&ELLIPSIS) {
                    return Err(EinsumError::DroppedEllipsis);
                }
                out
            }
            None => core::iter::once(ELLIPSIS)
                .chain((b'A'..=b'z').filter(|&l| count(l) == 1))
                .collect(),
        };
        Ok(Self { inputs, output })
    }

    /// How many axes the ellipsis of this operand stands for at this rank;
    /// `None` without an ellipsis, or if the rank is too small.
    ///
    /// ```
    /// let e = ndarray::simd::Einsum::parse("...ij,j->...i").unwrap();
    /// assert_eq!((e.ellipsis_rank(0, 5), e.ellipsis_rank(1, 1)), (Some(3), None));
    /// ```
    pub fn ellipsis_rank(&self, operand: usize, rank: usize) -> Option<usize> {
        let t = self.inputs.get(operand)?;
        t.contains(&ELLIPSIS)
            .then(|| (rank + 1).checked_sub(t.len()))?
    }

    fn bind(&self, shapes: &[&[usize]]) -> Result<Bound, EinsumError> {
        if shapes.len() != self.inputs.len() {
            return Err(EinsumError::Operands {
                terms: self.inputs.len(),
                given: shapes.len(),
            });
        }
        let mut width = 0;
        for (i, (t, s)) in self.inputs.iter().zip(shapes).enumerate() {
            let w = if t.contains(&ELLIPSIS) {
                self.ellipsis_rank(i, s.len())
            } else {
                (t.len() == s.len()).then_some(0)
            };
            width = width.max(w.ok_or(EinsumError::Rank { operand: i })?);
        }
        // The first axis of every label.
        let mut start = [None; 128];
        let mut n = 0;
        let mut place = |t: &[u8]| {
            for &l in t {
                start[l as usize].get_or_insert_with(|| {
                    let at = n;
                    n += if l == ELLIPSIS { width } else { 1 };
                    at
                });
            }
            n
        };
        let kept = place(&self.output);
        let n = self.inputs.iter().fold(kept, |_, t| place(t));

        let mut sizes = vec![1; n];
        let mut axes = Vec::with_capacity(shapes.len());
        for (i, (t, shape)) in self.inputs.iter().zip(shapes).enumerate() {
            let mut own = Vec::with_capacity(shape.len());
            for &l in t {
                let at = start[l as usize].expect("placed above");
                if l == ELLIPSIS {
                    // Aligned to the right, as broadcasting is.
                    let w = shape.len() + 1 - t.len();
                    own.extend(at + width - w..at + width);
                } else {
                    own.push(at);
                }
            }
            for (d, (&a, &size)) in own.iter().zip(*shape).enumerate() {
                let differ = |a: usize| {
                    Err(EinsumError::Size {
                        operand: i,
                        sizes: [a, size],
                    })
                };
                if let Some(first) = own[..d].iter().position(|&b| b == a) {
                    if shape[first] != size {
                        return differ(shape[first]);
                    }
                }
                if sizes[a] == 1 {
                    sizes[a] = size;
                } else if size != 1 && size != sizes[a] {
                    return differ(sizes[a]);
                }
            }
            axes.push(own);
        }
        Ok(Bound { axes, sizes, kept })
    }

    /// The output shape for operands of these shapes.
    ///
    /// ```
    /// let e = ndarray::simd::Einsum::parse("bij,bjk->bik").unwrap();
    /// assert_eq!(e.output_shape(&[&[8, 2, 3], &[8, 3, 4]]), Ok(vec![8, 2, 4]));
    /// ```
    pub fn output_shape(&self, shapes: &[&[usize]]) -> Result<Vec<usize>, EinsumError> {
        let mut b = self.bind(shapes)?;
        b.sizes.truncate(b.kept);
        Ok(b.sizes)
    }

    /// Evaluate. The result has standard layout.
    ///
    /// ```
    /// use ndarray::{arr1, simd::Einsum};
    /// let x = arr1(&[1e8f32, 1.0, -1e8]).into_dyn();
    /// // The sum is f64, so the 1 is not lost.
    /// assert_eq!(Einsum::parse("i->").unwrap().eval(&[x.view()]).unwrap().sum(), 1.0);
    /// ```
    pub fn eval(&self, operands: &[ArrayViewD<'_, f32>]) -> Result<ArrayD<f32>, EinsumError> {
        let shapes: Vec<&[usize]> = operands.iter().map(|o| o.shape()).collect();
        let Bound { axes, sizes, kept } = self.bind(&shapes)?;
        if sizes[kept..].contains(&0) {
            // A sum of no terms, whatever the operands hold.
            return Ok(ArrayD::zeros(IxDyn(&sizes[..kept])));
        }
        let terms: Vec<ArrayViewD<'_, f32>> = operands
            .iter()
            .zip(&axes)
            .map(|(o, a)| spread(o, a, sizes.len()))
            .collect();
        // The last operand that varies along each axis.
        let last = |a: usize| terms.iter().rposition(|t| t.shape()[a] != 1);
        let summed = |i: usize| -> Vec<usize> {
            (kept..sizes.len())
                .filter(|&a| last(a).is_some_and(|l| l <= i))
                .collect()
        };
        let end = terms.len() - 1;
        let mut acc = Term::Narrow(terms[0].view());
        for (i, t) in terms.iter().enumerate().take(end).skip(1) {
            acc = Term::Wide(acc.contract(Term::Narrow(t.view()), &summed(i)));
        }
        let out = if end == 0 {
            let axes = summed(0);
            if axes.is_empty() {
                terms[0].as_standard_layout().into_owned()
            } else {
                acc.reduce(&axes).mapv(f32::narrow)
            }
        } else {
            acc.contract(Term::Narrow(terms[end].view()), &summed(end))
        };
        // Only summed axes, now of size 1, follow the kept ones.
        let out = if out.is_standard_layout() {
            out
        } else {
            out.as_standard_layout().into_owned()
        };
        Ok(out
            .into_shape_with_order(IxDyn(&sizes[..kept]))
            .expect("summed axes have size 1"))
    }
}

/// The labels of one term, given without spaces.
fn term(mut t: &[(usize, u8)]) -> Result<Vec<u8>, EinsumError> {
    let mut labels = Vec::new();
    while let [(at, c), rest @ ..] = t {
        t = rest;
        match c {
            b'A'..=b'Z' | b'a'..=b'z' => labels.push(*c),
            b'.' => match rest {
                [(_, b'.'), (_, b'.'), rest @ ..] if !labels.contains(&ELLIPSIS) => {
                    labels.push(ELLIPSIS);
                    t = rest;
                }
                _ => return Err(EinsumError::Ellipsis { at: *at }),
            },
            _ => return Err(EinsumError::Character { at: *at }),
        }
    }
    Ok(labels)
}

/// `v` over `n` axes, its dimension `d` on axis `axes[d]`, size 1 elsewhere.
/// Dimensions that share an axis have the same size and give their diagonal.
fn spread<'a>(v: &ArrayViewD<'a, f32>, axes: &[usize], n: usize) -> ArrayViewD<'a, f32> {
    let (mut dim, mut strides) = (vec![1; n], vec![0isize; n]);
    for (d, &a) in axes.iter().enumerate() {
        dim[a] = v.shape()[d];
        strides[a] += v.strides()[d];
    }
    view(v, &dim, &strides)
}

/// The elements of `v` as another shape.
///
/// Every index of `(dim, strides)` must address an element of `v`; the callers
/// only add strides of equal dimensions or join adjacent ones.
fn view<'a, A>(v: &ArrayViewD<'a, A>, dim: &[usize], strides: &[isize]) -> ArrayViewD<'a, A> {
    let ptr = core::ptr::NonNull::new(v.as_ptr() as *mut A).expect("an array pointer is not null");
    let strides: Vec<usize> = strides.iter().map(|&s| s as usize).collect();
    // SAFETY: `ptr`, the lifetime and the element type are those of `v`, and by
    // the contract above every offset reached is one that `v` reaches.
    unsafe { ArrayView::new(ptr, IxDyn(dim), IxDyn(&strides)) }
}

/// An operand of a contraction, over all axes of the equation.
enum Term<'a> {
    Narrow(ArrayViewD<'a, f32>),
    Wide(ArrayD<f64>),
}

impl Term<'_> {
    fn shape(&self) -> &[usize] {
        match self {
            Term::Narrow(v) => v.shape(),
            Term::Wide(v) => v.shape(),
        }
    }

    /// Sum over `axes`, which stay with size 1.
    fn reduce(&self, axes: &[usize]) -> ArrayD<f64> {
        fn fold<A: Element>(v: ArrayViewD<'_, A>, a: usize) -> ArrayD<f64> {
            v.fold_axis(Axis(a), 0.0, |s, &x| s + x.wide())
                .insert_axis(Axis(a))
        }
        let (&first, rest) = axes.split_first().expect("an axis to sum");
        let sum = match self {
            Term::Narrow(v) => fold(v.view(), first),
            Term::Wide(v) => fold(v.view(), first),
        };
        rest.iter().fold(sum, |sum, &a| fold(sum.view(), a))
    }

    /// `self * other`, summed over `axes`, which stay with size 1.
    fn contract<O: Element>(self, other: Term<'_>, axes: &[usize]) -> ArrayD<O> {
        let varies = |t: &Term<'_>, a: usize| t.shape()[a] != 1;
        let only = |t: &Term<'_>, u: &Term<'_>| -> Vec<usize> {
            let own = axes.iter().copied();
            own.filter(|&a| varies(t, a) && !varies(u, a)).collect()
        };
        let (left, right) = (only(&self, &other), only(&other, &self));
        let both: Vec<usize> = axes
            .iter()
            .copied()
            .filter(|&a| varies(&self, a) && varies(&other, a))
            .collect();
        let l = if left.is_empty() {
            self
        } else {
            Term::Wide(self.reduce(&left))
        };
        let r = if right.is_empty() {
            other
        } else {
            Term::Wide(other.reduce(&right))
        };
        match (&l, &r) {
            (Term::Narrow(l), Term::Narrow(r)) => pair(l.view(), r.view(), &both),
            (Term::Narrow(l), Term::Wide(r)) => pair(l.view(), r.view(), &both),
            (Term::Wide(l), Term::Narrow(r)) => pair(l.view(), r.view(), &both),
            (Term::Wide(l), Term::Wide(r)) => pair(l.view(), r.view(), &both),
        }
    }
}

/// `l * r` summed over `axes`, along each of which both vary.
fn pair<A: Element, B: Element, O: Element>(l: ArrayViewD<'_, A>, r: ArrayViewD<'_, B>, axes: &[usize]) -> ArrayD<O> {
    let shape: Vec<usize> = (0..l.ndim())
        .map(|a| match (l.shape()[a], r.shape()[a]) {
            _ if axes.contains(&a) => 1,
            (1, d) | (d, _) => d,
        })
        .collect();
    let mut out = ArrayD::<O>::default(IxDyn(&shape));
    if axes.is_empty() {
        Zip::from(&mut out)
            .and_broadcast(&l)
            .and_broadcast(&r)
            .for_each(|o, &a, &b| *o = O::narrow(a.wide() * b.wide()));
        return out;
    }
    // Four groups of axes: in both and kept (batch), left only (rows), summed,
    // right only (columns).
    let (mut batch, mut rows, mut cols) = (Vec::new(), Vec::new(), Vec::new());
    for a in (0..l.ndim()).filter(|a| !axes.contains(a)) {
        match (l.shape()[a] != 1, r.shape()[a] != 1) {
            (true, true) => batch.push(a),
            (true, false) => rows.push(a),
            (false, true) => cols.push(a),
            (false, false) => {}
        }
    }
    matrices(l, r, [&batch, &rows, axes, &cols], out.view_mut());
    out
}

/// One matrix product per index of the batch axes.
fn matrices<A: Element, B: Element, O: Element>(
    l: ArrayViewD<'_, A>, r: ArrayViewD<'_, B>, [batch, rows, sum, cols]: [&[usize]; 4], mut out: ArrayViewMutD<'_, O>,
) {
    // A copy is made only where a group's axes are not evenly spaced in memory.
    let mut held = (None, None, None);
    let l = match join(l.shape(), l.strides(), batch, [rows, sum]) {
        Some((d, s)) => view(&l, &d, &s),
        None => held.0.insert(grouped(&l, batch, [rows, sum])).view(),
    };
    let r = match join(r.shape(), r.strides(), batch, [sum, cols]) {
        Some((d, s)) => view(&r, &d, &s),
        None => held.1.insert(grouped(&r, batch, [sum, cols])).view(),
    };
    let joined = join(out.shape(), out.strides(), batch, [rows, cols]);
    let mut dst = match &joined {
        Some((d, s)) => {
            let ptr = core::ptr::NonNull::new(out.as_mut_ptr()).expect("an array pointer is not null");
            let s: Vec<usize> = s.iter().map(|&s| s as usize).collect();
            // SAFETY: `out` is borrowed mutably for as long as `dst` lives (it is
            // not used again on this path), and `join` addresses each of its
            // elements exactly once.
            unsafe { ArrayViewMut::new(ptr, IxDyn(d), IxDyn(&s)) }
        }
        None => held
            .2
            .insert(ArrayD::<O>::default(grouped_shape(out.shape(), batch, [rows, cols])))
            .view_mut(),
    };
    let mut scratch = Scratch::new();
    let lead: Vec<usize> = dst.shape()[..batch.len()].to_vec();
    for at in crate::indices(IxDyn(&lead)) {
        let (mut a, mut b, mut c) = (l.view(), r.view(), dst.view_mut());
        for j in 0..lead.len() {
            let i = at[j];
            a = a.index_axis_move(Axis(0), i);
            b = b.index_axis_move(Axis(0), i);
            c = c.index_axis_move(Axis(0), i);
        }
        let two = "two groups are left";
        let a = a.into_dimensionality::<Ix2>().expect(two);
        let b = b.into_dimensionality::<Ix2>().expect(two);
        let c = c.into_dimensionality::<Ix2>().expect(two);
        product(1.0, a, b, 0.0, None, c, &mut scratch);
    }
    if let Some(tmp) = held.2 {
        let order: Vec<usize> = [batch, rows, cols].concat();
        let mut out = permuted(out, &order);
        let shape: Vec<usize> = out.shape().to_vec();
        let tmp = tmp
            .into_shape_with_order(IxDyn(&shape))
            .expect("same elements");
        out.assign(&tmp);
    }
}

/// The batch axes as they are, then each group as one dimension, if the axes of
/// each group are evenly spaced (the last one fastest).
fn join(
    shape: &[usize], strides: &[isize], batch: &[usize], groups: [&[usize]; 2],
) -> Option<(Vec<usize>, Vec<isize>)> {
    let mut dim: Vec<usize> = batch.iter().map(|&a| shape[a]).collect();
    let mut step: Vec<isize> = batch.iter().map(|&a| strides[a]).collect();
    for g in groups {
        let (mut d, mut s) = (1usize, 0isize);
        for &a in g.iter().rev() {
            if shape[a] == 1 {
                continue;
            }
            if d == 1 {
                s = strides[a];
            } else if strides[a] != s * d as isize {
                return None;
            }
            d *= shape[a];
        }
        dim.push(d);
        step.push(s);
    }
    Some((dim, step))
}

fn grouped_shape(shape: &[usize], batch: &[usize], groups: [&[usize]; 2]) -> IxDyn {
    let mut dim: Vec<usize> = batch.iter().map(|&a| shape[a]).collect();
    dim.extend(groups.map(|g| g.iter().map(|&a| shape[a]).product::<usize>()));
    IxDyn(&dim)
}

/// A copy of `v` laid out by group.
fn grouped<A: Element>(v: &ArrayViewD<'_, A>, batch: &[usize], groups: [&[usize]; 2]) -> ArrayD<A> {
    let order = [batch, groups[0], groups[1]].concat();
    permuted(v.view(), &order)
        .as_standard_layout()
        .into_owned()
        .into_shape_with_order(grouped_shape(v.shape(), batch, groups))
        .expect("same elements")
}

/// The axes `order`, then all others (of size 1).
fn permuted<S: crate::RawData>(v: crate::ArrayBase<S, IxDyn>, order: &[usize]) -> crate::ArrayBase<S, IxDyn> {
    let mut all = order.to_vec();
    all.extend((0..v.ndim()).filter(|a| !order.contains(a)));
    v.permuted_axes(IxDyn(&all))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{arr1, arr2, s, Array, ShapeBuilder};

    fn step(z: &mut u64) -> usize {
        *z = z
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*z >> 33) as usize
    }

    /// Small integers, so that every sum below is exact in f32.
    fn ints(shape: &[usize], z: &mut u64) -> ArrayD<f32> {
        Array::from_shape_simple_fn(IxDyn(shape), || (step(z) % 7) as f32 - 3.0)
    }

    /// Every index of every label, straight from the definition.
    fn brute(eq: &Einsum, ops: &[ArrayViewD<'_, f32>]) -> ArrayD<f32> {
        let shapes: Vec<&[usize]> = ops.iter().map(|o| o.shape()).collect();
        let b = eq.bind(&shapes).unwrap();
        let mut out = ArrayD::<f64>::zeros(IxDyn(&b.sizes[..b.kept]));
        for at in crate::indices(IxDyn(&b.sizes)) {
            let mut p = 1.0f64;
            for (o, axes) in ops.iter().zip(&b.axes) {
                let i: Vec<usize> = axes
                    .iter()
                    .zip(o.shape())
                    .map(|(&a, &d)| if d == 1 { 0 } else { at[a] })
                    .collect();
                p *= f64::from(o[IxDyn(&i)]);
            }
            let i: Vec<usize> = (0..b.kept).map(|a| at[a]).collect();
            out[IxDyn(&i)] += p;
        }
        out.mapv(|v| v as f32)
    }

    fn eval(eq: &str, ops: &[ArrayViewD<'_, f32>]) -> ArrayD<f32> {
        Einsum::parse(eq).unwrap().eval(ops).unwrap()
    }

    #[test]
    fn equations_equal_the_definition() {
        let cases: &[(&str, &[&[usize]])] = &[
            ("ij,jk->ik", &[&[3, 5], &[5, 9]]),
            ("ij,jk->ki", &[&[3, 5], &[5, 9]]),
            ("ji,jk", &[&[5, 3], &[5, 9]]),
            ("ij,j->i", &[&[40, 5], &[5]]),
            ("bhqd,bhkd->bhqk", &[&[2, 3, 4, 5], &[2, 3, 6, 5]]),
            ("bhql,blhd->bqhd", &[&[2, 3, 4, 5], &[2, 5, 3, 6]]),
            ("abij,cijd->cabd", &[&[2, 3, 4, 5], &[2, 4, 5, 3]]),
            ("aibj,jci->acb", &[&[2, 4, 3, 5], &[5, 2, 4]]),
            ("i,j->ij", &[&[3], &[4]]),
            ("i,i->i", &[&[4], &[4]]),
            ("ij,ij->", &[&[3, 4], &[3, 4]]),
            ("ij,k->k", &[&[3, 4], &[5]]),
            ("ij,kl->jl", &[&[3, 4], &[5, 2]]),
            ("ij,jk,kl->il", &[&[3, 4], &[4, 5], &[5, 2]]),
            ("ij,jk,j->ik", &[&[3, 4], &[4, 5], &[4]]),
            ("i,i,i->", &[&[4], &[4], &[4]]),
            ("a,b,c->cab", &[&[2], &[3], &[4]]),
            ("ii->i", &[&[4, 4]]),
            ("ii", &[&[4, 4]]),
            ("iij->ji", &[&[4, 4, 3]]),
            ("iij,jkk->ik", &[&[4, 4, 3], &[3, 5, 5]]),
            ("ij->", &[&[3, 4]]),
            ("ijk->kj", &[&[3, 4, 2]]),
            ("i...j->...ij", &[&[2, 5, 3]]),
            ("...ij,...jk->...ik", &[&[5, 1, 2, 3], &[4, 3, 2]]),
            ("...ij,jk", &[&[5, 2, 3], &[3, 2]]),
            ("i...,i...->...", &[&[2, 3], &[2, 1]]),
            ("ij,jk->ik", &[&[2, 1], &[3, 4]]),
            ("ij,ij->ij", &[&[2, 1], &[2, 3]]),
            ("ij,jk->ik", &[&[2, 0], &[0, 4]]),
            ("ij,jk->ik", &[&[0, 3], &[3, 4]]),
            ("ij,j->i", &[&[2, 0], &[1]]),
            (",i->i", &[&[], &[3]]),
            ("", &[&[]]),
            ("->", &[&[]]),
            ("bA", &[&[2, 3]]),
            ("i j , j k - > i k", &[&[2, 3], &[3, 4]]),
            ("i . . .-> ... i", &[&[2, 3]]),
            ("i->...i", &[&[3]]),
        ];
        let mut z = 1;
        for (eq, shapes) in cases {
            let ops: Vec<_> = shapes.iter().map(|s| ints(s, &mut z)).collect();
            let ops: Vec<_> = ops.iter().map(|o| o.view()).collect();
            let e = Einsum::parse(eq).unwrap();
            let got = e.eval(&ops).unwrap();
            assert_eq!(got, brute(&e, &ops), "{eq}");
            assert_eq!(got.shape(), e.output_shape(shapes).unwrap(), "{eq}");
            assert!(got.is_standard_layout(), "{eq}");
        }
    }

    /// Random equations over four labels, sizes with 1 and 0 among them, and
    /// operands that are transposed, reversed or strided in memory.
    #[test]
    fn random_equations_and_layouts_equal_the_definition() {
        let mut z = 7;
        let mut contracted = 0;
        for _ in 0..3000 {
            let sizes = [2, 3, 4, if step(&mut z) % 9 == 0 { 0 } else { 5 }];
            let count = 1 + step(&mut z) % 3;
            let (mut eq, mut arrays) = (Vec::new(), Vec::new());
            let mut used = Vec::new();
            for _ in 0..count {
                let rank = step(&mut z) % 4;
                let t: Vec<usize> = (0..rank).map(|_| step(&mut z) % 4).collect();
                let one = step(&mut z) % 12;
                let shape: Vec<usize> = t
                    .iter()
                    .map(|&l| if l == one { 1 } else { sizes[l] })
                    .collect();
                // Stored with the axes reversed, twice as long, then viewed back.
                let stored: Vec<usize> = shape.iter().rev().map(|d| 2 * d).collect();
                let mut a = ints(&stored, &mut z).reversed_axes();
                a.slice_each_axis_inplace(|_| crate::Slice::new(0, None, 2));
                if rank > 0 && step(&mut z) % 2 == 0 {
                    a.invert_axis(Axis(step(&mut z) % rank));
                }
                eq.push(t.iter().map(|&l| b"iJkl"[l] as char).collect::<String>());
                used.extend(t);
                arrays.push(a);
            }
            let mut out: Vec<usize> = Vec::new();
            for _ in 0..step(&mut z) % 4 {
                let l = step(&mut z) % 4;
                if used.contains(&l) && !out.contains(&l) {
                    out.push(l);
                }
            }
            contracted += usize::from(count > 1 && out.len() < 2);
            let out: String = out.iter().map(|&l| b"iJkl"[l] as char).collect();
            let eq = format!("{}->{out}", eq.join(","));
            let e = Einsum::parse(&eq).unwrap();
            let ops: Vec<_> = arrays.iter().map(|a| a.view()).collect();
            let shapes: Vec<_> = ops.iter().map(|o| o.shape()).collect();
            assert_eq!(e.eval(&ops).unwrap(), brute(&e, &ops), "{eq} {shapes:?}");
        }
        assert!(contracted > 500);
    }

    #[test]
    fn a_sum_is_rounded_once() {
        let x = arr1(&[1e8f32, 1.0, -1e8]).into_dyn();
        let one = arr1(&[1.0f32; 3]).into_dyn();
        // An f32 sum would lose the 1.
        assert_eq!(eval("i->", &[x.view()]).sum(), 1.0);
        assert_eq!(eval("i,i->", &[x.view(), one.view()]).sum(), 1.0);
        assert_eq!(eval("i,i,i->", &[x.view(), one.view(), one.view()]).sum(), 1.0);
        // An f32 intermediate would lose it here: (1 + 2^-23)^2 needs 47 bits.
        let m = arr1(&[-1.0f32, 1.0]).into_dyn();
        let a = Array::from_shape_vec(IxDyn(&[2, 1]), vec![1.0f32 + 2.0 * f32::EPSILON, 1.0 + f32::EPSILON]).unwrap();
        let b = Array::from_shape_vec(IxDyn(&[2, 1]), vec![1.0f32, 1.0 + f32::EPSILON]).unwrap();
        let got = eval("aj,aj,a->j", &[a.view(), b.view(), m.view()]).sum();
        assert_eq!(got, f32::EPSILON * f32::EPSILON);
    }

    #[test]
    fn a_sum_of_no_terms_is_zero_next_to_infinity() {
        let none = ArrayD::<f32>::zeros(IxDyn(&[0]));
        let inf = arr1(&[f32::INFINITY, f32::NAN]).into_dyn();
        let zero = arr1(&[0.0f32; 2]).into_dyn();
        assert_eq!(eval("i,j->j", &[none.view(), inf.view()]), zero);
        assert_eq!(eval("j,i->j", &[inf.view(), none.view()]), zero);
        assert_eq!(eval("j,i,j->j", &[inf.view(), none.view(), inf.view()]), zero);
        // Not a rule about zeros: a term that is there counts.
        let some = arr1(&[0.0f32]).into_dyn();
        assert!(eval("i,j->j", &[some.view(), inf.view()])
            .iter()
            .all(|v| v.is_nan()));
    }

    #[test]
    fn a_plain_transpose_keeps_every_bit() {
        let nan = f32::from_bits(0x7fc1_2345);
        let a = arr2(&[[nan, -0.0], [f32::MIN_POSITIVE / 4.0, 1.0]]).into_dyn();
        let t = eval("ij->ji", &[a.view()]);
        assert!(t.iter().zip(a.t()).all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    /// A contraction whose groups are contiguous reads its operands in place.
    #[test]
    fn contiguous_groups_are_joined_not_copied() {
        let a = Array::<f32, _>::zeros((2, 3, 4, 5)).into_dyn();
        let joined = join(a.shape(), a.strides(), &[0], [&[1], &[2, 3]]).unwrap();
        assert_eq!(joined, (vec![2, 3, 20], vec![60, 20, 1]));
        assert!(join(a.shape(), a.strides(), &[], [&[0, 2], &[1, 3]]).is_none());
        let f = Array::<f32, _>::zeros((2, 3).f()).into_dyn();
        assert!(join(f.shape(), f.strides(), &[], [&[0, 1], &[]]).is_none());
        assert!(join(f.shape(), f.strides(), &[], [&[1, 0], &[]]).is_some());
        let every_other = a.slice(s![.., .., .., ..;2]).into_dyn();
        assert!(join(every_other.shape(), every_other.strides(), &[], [&[2, 3], &[0, 1]]).is_none());
    }

    #[test]
    fn refusals_are_typed() {
        use EinsumError::*;
        let parse = |e: &str| Einsum::parse(e).unwrap_err();
        assert_eq!(parse("ij,j?->i"), Character { at: 4 });
        assert_eq!(parse("i,\u{e9}"), Character { at: 2 });
        assert_eq!(parse("i->i->i"), Character { at: 4 });
        assert_eq!(parse("i->i,"), Character { at: 4 });
        assert_eq!(parse("i..j"), Ellipsis { at: 1 });
        assert_eq!(parse("i...j..."), Ellipsis { at: 5 });
        assert_eq!(parse("...->......"), Ellipsis { at: 8 });
        assert_eq!(parse("ij->ik"), UnknownOutput('k'));
        assert_eq!(parse("ij->ii"), RepeatedOutput('i'));
        assert_eq!(parse("...i->i"), DroppedEllipsis);
        let shape = |e: &str, s: &[&[usize]]| Einsum::parse(e).unwrap().output_shape(s).unwrap_err();
        assert_eq!(shape("i,i", &[&[2]]), Operands { terms: 2, given: 1 });
        assert_eq!(shape("ij,j", &[&[2, 3], &[]]), Rank { operand: 1 });
        assert_eq!(shape("i...j", &[&[2]]), Rank { operand: 0 });
        assert_eq!(
            shape("i,i", &[&[2], &[3]]),
            Size {
                operand: 1,
                sizes: [2, 3]
            }
        );
        assert_eq!(
            shape("ii", &[&[3, 1]]),
            Size {
                operand: 0,
                sizes: [3, 1]
            }
        );
        assert_eq!(
            shape("ii", &[&[1, 3]]),
            Size {
                operand: 0,
                sizes: [1, 3]
            }
        );
        assert_eq!(
            shape("...i,...i->...", &[&[2, 4], &[3, 4]]),
            Size {
                operand: 1,
                sizes: [2, 3]
            }
        );
    }

    #[test]
    fn the_implied_output_is_in_ascii_order_after_the_ellipsis() {
        let e = Einsum::parse("bA...,cb").unwrap();
        assert_eq!(e.output, b".Ac");
        assert_eq!(e.ellipsis_rank(0, 5), Some(3));
        assert_eq!(e.ellipsis_rank(0, 1), None);
        assert_eq!(e.ellipsis_rank(1, 2), None);
    }
}
