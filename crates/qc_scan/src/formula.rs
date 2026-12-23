//! Formulas of named variables.

use thiserror::Error;

/// A formula of named variables, such as `-r * sin(theta / 2)`.
///
/// It consists of numbers, variables, the constant `pi`, the operators `+ - * / ^`, parentheses and
/// the functions `sqrt`, `sin`, `cos`, `tan`, `asin`, `acos` and `atan`, with angles in radians.
/// `^` binds more tightly than a sign before it (`-x^2` is `-(x^2)`) and groups from the right
/// (`x^y^z` is `x^(y^z)`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Formula {
    /// The operations in the order they are carried out on a stack of values.
    operations: Vec<Operation>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Operation {
    /// Puts a number on the stack.
    Number(f64),
    /// Puts the variable with this index on the stack.
    Variable(usize),
    /// Replaces the last value.
    Negate,
    /// Replaces the last value by the function of it.
    Call(Function),
    /// Replaces the last two values by the result.
    Binary(Operator),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operator {
    Add,
    Subtract,
    Multiply,
    Divide,
    Power,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Function {
    Sqrt,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
}

/// The name of the constant π, which no variable can have.
pub(crate) const PI_NAME: &str = "pi";

/// How deeply parentheses, signs and powers can be nested, so that no input overflows the stack.
const MAX_DEPTH: usize = 100;

/// Why a text is not a formula.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("invalid formula `{formula}`, character {position}: {reason}")]
pub struct FormulaError {
    /// The text of the formula.
    pub formula: String,
    /// The position of the first character that doesn't fit, counted from 1. At the end of the
    /// text, one more than its length.
    pub position: usize,
    /// What is wrong.
    pub reason: String,
}

impl Formula {
    /// Parses a formula of the given variables.
    ///
    /// # Errors
    ///
    /// Returns a [`FormulaError`] if `text` isn't a formula or has a name that is not in
    /// `variables`.
    pub(crate) fn parse(text: &str, variables: &[&str]) -> Result<Self, FormulaError> {
        let mut parser = Parser {
            characters: text.chars().collect(),
            next: 0,
            depth: 0,
            variables,
            operations: Vec::new(),
        };
        parser
            .sum()
            .and_then(|()| match parser.peek() {
                None => Ok(()),
                Some(_) => Err("expected an operator or the end".to_owned()),
            })
            .map_err(|reason| FormulaError {
                formula: text.to_owned(),
                position: parser.next + 1,
                reason,
            })?;
        Ok(Self {
            operations: parser.operations,
        })
    }

    /// Returns the formula of a constant.
    pub(crate) fn constant(value: f64) -> Self {
        Self {
            operations: vec![Operation::Number(value)],
        }
    }

    /// Returns whether the variable with the given index is in the formula.
    pub(crate) fn has_variable(&self, index: usize) -> bool {
        self.operations.contains(&Operation::Variable(index))
    }

    /// Returns the value of the formula, for the values of the variables in the order they had in
    /// [`parse`](Self::parse). It isn't finite where the formula is undefined.
    pub(crate) fn evaluate(&self, variables: &[f64]) -> f64 {
        let mut stack = Vec::new();
        let pop = |stack: &mut Vec<f64>| stack.pop().expect("the parser gives every operation its operands");
        for operation in &self.operations {
            let value = match *operation {
                Operation::Number(value) => value,
                Operation::Variable(index) => variables[index],
                Operation::Negate => -pop(&mut stack),
                Operation::Call(function) => function.apply(pop(&mut stack)),
                Operation::Binary(operator) => {
                    let right = pop(&mut stack);
                    operator.apply(pop(&mut stack), right)
                }
            };
            stack.push(value);
        }
        pop(&mut stack)
    }
}

impl Operator {
    fn apply(self, left: f64, right: f64) -> f64 {
        match self {
            Self::Add => left + right,
            Self::Subtract => left - right,
            Self::Multiply => left * right,
            Self::Divide => left / right,
            Self::Power => left.powf(right),
        }
    }
}

impl Function {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "sqrt" => Self::Sqrt,
            "sin" => Self::Sin,
            "cos" => Self::Cos,
            "tan" => Self::Tan,
            "asin" => Self::Asin,
            "acos" => Self::Acos,
            "atan" => Self::Atan,
            _ => return None,
        })
    }

    fn apply(self, x: f64) -> f64 {
        match self {
            Self::Sqrt => x.sqrt(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Tan => x.tan(),
            Self::Asin => x.asin(),
            Self::Acos => x.acos(),
            Self::Atan => x.atan(),
        }
    }
}

/// A recursive-descent parser with one method per level of precedence, which adds the operations of
/// what it reads to `operations`. After an error, `next` is where it is.
struct Parser<'a> {
    characters: Vec<char>,
    /// The index of the next character.
    next: usize,
    depth: usize,
    variables: &'a [&'a str],
    operations: Vec<Operation>,
}

impl Parser<'_> {
    /// Returns the next character that isn't white space, without taking it.
    fn peek(&mut self) -> Option<char> {
        while self.characters.get(self.next).is_some_and(|c| c.is_whitespace()) {
            self.next += 1;
        }
        self.characters.get(self.next).copied()
    }

    /// Takes the next character if it is `expected`.
    fn take(&mut self, expected: char) -> bool {
        let found = self.peek() == Some(expected);
        self.next += usize::from(found);
        found
    }

    /// Takes characters as long as `belongs` accepts them.
    fn take_while(&mut self, belongs: impl Fn(char) -> bool) -> String {
        let start = self.next;
        while self.characters.get(self.next).is_some_and(|&c| belongs(c)) {
            self.next += 1;
        }
        self.characters[start..self.next].iter().collect()
    }

    /// Reads terms with `+` and `-` between them.
    fn sum(&mut self) -> Result<(), String> {
        self.product()?;
        loop {
            let operator = match self.peek() {
                Some('+') => Operator::Add,
                Some('-') => Operator::Subtract,
                _ => return Ok(()),
            };
            self.next += 1;
            self.product()?;
            self.operations.push(Operation::Binary(operator));
        }
    }

    /// Reads factors with `*` and `/` between them.
    fn product(&mut self) -> Result<(), String> {
        self.signed()?;
        loop {
            let operator = match self.peek() {
                Some('*') => Operator::Multiply,
                Some('/') => Operator::Divide,
                _ => return Ok(()),
            };
            self.next += 1;
            self.signed()?;
            self.operations.push(Operation::Binary(operator));
        }
    }

    /// Reads a power with any number of signs before it. Every nested part of a formula goes
    /// through here, so the depth is counted here.
    fn signed(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(format!("more than {MAX_DEPTH} nested parts"));
        }
        if self.take('-') {
            self.signed()?;
            self.operations.push(Operation::Negate);
        } else if self.take('+') {
            self.signed()?;
        } else {
            self.power()?;
        }
        self.depth -= 1;
        Ok(())
    }

    /// Reads an operand, possibly with `^` and an exponent.
    fn power(&mut self) -> Result<(), String> {
        self.operand()?;
        if self.take('^') {
            self.signed()?;
            self.operations.push(Operation::Binary(Operator::Power));
        }
        Ok(())
    }

    /// Reads a number, a name, a function with its argument, or a formula in parentheses.
    fn operand(&mut self) -> Result<(), String> {
        match self.peek() {
            Some('(') => self.parenthesised(),
            Some(c) if c.is_ascii_digit() || c == '.' => self.number(),
            Some(c) if c.is_ascii_alphabetic() || c == '_' => self.name(),
            _ => Err("expected a number, a variable, a function or `(`".to_owned()),
        }
    }

    fn parenthesised(&mut self) -> Result<(), String> {
        if !self.take('(') {
            return Err("expected `(`".to_owned());
        }
        self.sum()?;
        if !self.take(')') {
            return Err("expected an operator or `)`".to_owned());
        }
        Ok(())
    }

    /// Reads a number such as `2`, `.5` or `1.5e-3`.
    fn number(&mut self) -> Result<(), String> {
        let start = self.next;
        let mut text = self.take_while(|c| c.is_ascii_digit() || c == '.');
        if matches!(self.characters.get(self.next), Some('e' | 'E')) {
            text.push('e');
            self.next += 1;
            if let Some(&sign @ ('+' | '-')) = self.characters.get(self.next) {
                text.push(sign);
                self.next += 1;
            }
            text += &self.take_while(|c| c.is_ascii_digit());
        }
        match text.parse() {
            Ok(value) => {
                self.operations.push(Operation::Number(value));
                Ok(())
            }
            Err(_) => {
                self.next = start;
                Err("invalid number".to_owned())
            }
        }
    }

    /// Reads a function with its argument, the constant `pi` or a variable.
    fn name(&mut self) -> Result<(), String> {
        let start = self.next;
        let name = self.take_while(|c| c.is_ascii_alphanumeric() || c == '_');
        if self.peek() == Some('(') {
            let Some(function) = Function::from_name(&name) else {
                self.next = start;
                return Err(format!("unknown function `{name}`"));
            };
            self.parenthesised()?;
            self.operations.push(Operation::Call(function));
        } else if name == PI_NAME {
            self.operations.push(Operation::Number(std::f64::consts::PI));
        } else if let Some(index) = self.variables.iter().position(|&variable| variable == name) {
            self.operations.push(Operation::Variable(index));
        } else {
            self.next = start;
            return Err(format!("`{name}` is not a variable of the grid"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use qc_utils::assert_approx_eq;

    use super::*;

    /// The value for `x = 3`, `y_1 = 0.5`.
    fn value(text: &str) -> f64 {
        Formula::parse(text, &["x", "y_1"]).unwrap().evaluate(&[3.0, 0.5])
    }

    #[test]
    fn test_values() {
        for (text, expected) in [
            ("2", 2.0),
            (" .5 ", 0.5),
            ("1.5e-3", 1.5e-3),
            ("2E+1", 20.0),
            ("x", 3.0),
            // Precedence and grouping, with values that differ for any other reading.
            ("1 + 2 * x", 7.0),
            ("(1 + 2) * x", 9.0),
            ("10 - 4 - x", 3.0),
            ("12 / 4 / x", 1.0),
            ("12 / 4 * x", 9.0),
            ("-x^2", -9.0),
            ("(-x)^2", 9.0),
            ("2^x^2", 512.0),
            ("2^-1", 0.5),
            ("2*x^2", 18.0),
            ("2 * -x", -6.0),
            ("1 - -+x", 4.0),
            ("sqrt(x*x + 16)", 5.0),
            ("x*y_1", 1.5),
        ] {
            assert_eq!(value(text), expected, "{text}");
        }
        for (text, expected) in [
            ("sin(pi/6)", 0.5),
            ("cos(pi/3)", 0.5),
            ("tan(pi/4)", 1.0),
            ("asin(1)", PI / 2.0),
            ("acos(y_1)", PI / 3.0),
            ("atan(1)", PI / 4.0),
        ] {
            assert_approx_eq!(value(text), expected, 1e-15, "{text}");
        }
        assert!(value("sqrt(-1)").is_nan() && value("1/(x - 3)").is_infinite());
    }

    #[test]
    fn test_variables_in_formula() {
        let formula = Formula::parse("2*b + sin(b)", &["a", "b"]).unwrap();
        assert!(!formula.has_variable(0) && formula.has_variable(1));
        assert!(!Formula::constant(1.0).has_variable(0));
    }

    #[test]
    fn test_errors_have_positions() {
        for (text, position, reason) in [
            ("", 1, "expected a number, a variable, a function or `(`"),
            ("1 +", 4, "expected a number, a variable, a function or `(`"),
            ("2 x", 3, "expected an operator or the end"),
            ("2x", 2, "expected an operator or the end"),
            ("(1 + x", 7, "expected an operator or `)`"),
            ("1)", 2, "expected an operator or the end"),
            ("1 + 1.2.3", 5, "invalid number"),
            ("1e", 1, "invalid number"),
            ("x + z", 5, "`z` is not a variable of the grid"),
            ("2*sen(x)", 3, "unknown function `sen`"),
            ("sin x", 1, "`sin` is not a variable of the grid"),
            ("α", 1, "expected a number, a variable, a function or `(`"),
        ] {
            assert_eq!(
                Formula::parse(text, &["x"]),
                Err(FormulaError {
                    formula: text.to_owned(),
                    position,
                    reason: reason.to_owned()
                })
            );
        }
    }

    #[test]
    fn test_long_and_deep_formulas() {
        // Long sums are not nested.
        assert_eq!(value(&vec!["1"; 100_000].join("+")), 1e5);
        let nested = |depth: usize| format!("{}1{}", "(".repeat(depth), ")".repeat(depth));
        assert_eq!(value(&nested(MAX_DEPTH - 1)), 1.0);
        for text in [nested(100_000), "-".repeat(100_000), "2^".repeat(100_000)] {
            let error = Formula::parse(&text, &[]).unwrap_err();
            assert_eq!(error.reason, "more than 100 nested parts");
        }
    }
}
