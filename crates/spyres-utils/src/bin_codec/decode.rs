// SPDX-License-Identifier: GPL-3.0-or-later
//! Deserializer half of the deterministic IEEE-754 little-endian binary codec.

use serde::de::{
    self, DeserializeSeed, EnumAccess, MapAccess, SeqAccess, VariantAccess,
    Visitor,
};

use super::BinCodecError;

macro_rules! impl_deserialize_le_nums {
    ($($method:ident : $ty:ty : $visit:ident : $len:literal),* $(,)?) => {
        $(
            #[inline]
            fn $method<V: Visitor<'de>>(
                self,
                visitor: V,
            ) -> Result<V::Value, Self::Error> {
                visitor.$visit(<$ty>::from_le_bytes(self.read_array::<$len>()?))
            }
        )*
    };
}

pub(super) struct BinDeserializer<'de> {
    pub(super) input: &'de [u8],
    pub(super) pos: usize,
}

impl<'de> BinDeserializer<'de> {
    #[inline]
    fn read_bytes(&mut self, n: usize) -> Result<&'de [u8], BinCodecError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(BinCodecError::UnexpectedEof)?;
        let slice = self
            .input
            .get(self.pos..end)
            .ok_or(BinCodecError::UnexpectedEof)?;
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], BinCodecError> {
        let slice = self.read_bytes(N)?;
        let mut arr = [0_u8; N];
        arr.copy_from_slice(slice);
        Ok(arr)
    }

    #[inline]
    fn read_u64_len(&mut self) -> Result<usize, BinCodecError> {
        let raw = u64::from_le_bytes(self.read_array::<8>()?);
        let len = usize::try_from(raw).map_err(|_| {
            BinCodecError::InvalidEncoding(format!(
                "sequence length {raw} exceeds platform usize"
            ))
        })?;
        let remaining = self.input.len() - self.pos;
        if len > remaining && len > 1_048_576 {
            return Err(BinCodecError::InvalidEncoding(format!(
                "corrupt sequence length {len} exceeds remaining {remaining} bytes"
            )));
        }
        Ok(len)
    }
}

impl<'de> de::Deserializer<'de> for &mut BinDeserializer<'de> {
    type Error = BinCodecError;

    fn deserialize_any<V: Visitor<'de>>(
        self,
        _visitor: V,
    ) -> Result<V::Value, Self::Error> {
        Err(BinCodecError::InvalidEncoding(String::from(
            "binary codec is not self-describing",
        )))
    }

    #[inline]
    fn deserialize_bool<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        match self.read_bytes(1)?[0] {
            0 => visitor.visit_bool(false),
            1 => visitor.visit_bool(true),
            b => Err(BinCodecError::InvalidEncoding(format!(
                "invalid bool tag {b}"
            ))),
        }
    }

    #[inline]
    fn deserialize_u8<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_u8(self.read_bytes(1)?[0])
    }

    impl_deserialize_le_nums!(
        deserialize_i8: i8: visit_i8: 1,
        deserialize_i16: i16: visit_i16: 2,
        deserialize_i32: i32: visit_i32: 4,
        deserialize_i64: i64: visit_i64: 8,
        deserialize_i128: i128: visit_i128: 16,
        deserialize_u16: u16: visit_u16: 2,
        deserialize_u32: u32: visit_u32: 4,
        deserialize_u64: u64: visit_u64: 8,
        deserialize_u128: u128: visit_u128: 16,
        deserialize_f32: f32: visit_f32: 4,
        deserialize_f64: f64: visit_f64: 8,
    );

    #[inline]
    fn deserialize_char<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        let code = u32::from_le_bytes(self.read_array::<4>()?);
        let ch = char::from_u32(code).ok_or_else(|| {
            BinCodecError::InvalidEncoding(format!(
                "invalid scalar char {code}"
            ))
        })?;
        visitor.visit_char(ch)
    }

    #[inline]
    fn deserialize_str<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        let len = self.read_u64_len()?;
        let raw = self.read_bytes(len)?;
        let s = std::str::from_utf8(raw).map_err(|e| {
            BinCodecError::InvalidEncoding(format!("invalid UTF-8 string: {e}"))
        })?;
        visitor.visit_borrowed_str(s)
    }

    #[inline]
    fn deserialize_string<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.deserialize_str(visitor)
    }

    #[inline]
    fn deserialize_bytes<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        let len = self.read_u64_len()?;
        let raw = self.read_bytes(len)?;
        visitor.visit_borrowed_bytes(raw)
    }

    #[inline]
    fn deserialize_byte_buf<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.deserialize_bytes(visitor)
    }

    #[inline]
    fn deserialize_option<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        match self.read_bytes(1)?[0] {
            0 => visitor.visit_none(),
            1 => visitor.visit_some(self),
            b => Err(BinCodecError::InvalidEncoding(format!(
                "invalid option tag {b}"
            ))),
        }
    }

    #[inline]
    fn deserialize_unit<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_unit()
    }

    #[inline]
    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_unit()
    }

    #[inline]
    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_newtype_struct(self)
    }

    #[inline]
    fn deserialize_seq<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        let len = self.read_u64_len()?;
        visitor.visit_seq(FixedSeqAccess {
            de: self,
            remaining: len,
        })
    }

    #[inline]
    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_seq(FixedSeqAccess {
            de: self,
            remaining: len,
        })
    }

    #[inline]
    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.deserialize_tuple(len, visitor)
    }

    #[inline]
    fn deserialize_map<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        let len = self.read_u64_len()?;
        visitor.visit_map(FixedMapAccess {
            de: self,
            remaining: len,
        })
    }

    #[inline]
    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.deserialize_tuple(fields.len(), visitor)
    }

    #[inline]
    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_enum(BinEnumAccess { de: self })
    }

    #[inline]
    fn deserialize_identifier<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        let idx = u32::from_le_bytes(self.read_array::<4>()?);
        visitor.visit_u32(idx)
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(
        self,
        _visitor: V,
    ) -> Result<V::Value, Self::Error> {
        Err(BinCodecError::InvalidEncoding(String::from(
            "ignored fields are unsupported in binary codec",
        )))
    }
}

struct FixedSeqAccess<'a, 'de> {
    de: &'a mut BinDeserializer<'de>,
    remaining: usize,
}

impl<'de> SeqAccess<'de> for FixedSeqAccess<'_, 'de> {
    type Error = BinCodecError;

    #[inline]
    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        if self.remaining == 0 {
            return Ok(None);
        }
        self.remaining -= 1;
        seed.deserialize(&mut *self.de).map(Some)
    }

    #[inline]
    fn size_hint(&self) -> Option<usize> {
        Some(self.remaining.min(4096))
    }
}

struct FixedMapAccess<'a, 'de> {
    de: &'a mut BinDeserializer<'de>,
    remaining: usize,
}

impl<'de> MapAccess<'de> for FixedMapAccess<'_, 'de> {
    type Error = BinCodecError;

    #[inline]
    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        if self.remaining == 0 {
            return Ok(None);
        }
        self.remaining -= 1;
        seed.deserialize(&mut *self.de).map(Some)
    }

    #[inline]
    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        seed.deserialize(&mut *self.de)
    }
}

struct BinEnumAccess<'a, 'de> {
    de: &'a mut BinDeserializer<'de>,
}

impl<'de> EnumAccess<'de> for BinEnumAccess<'_, 'de> {
    type Error = BinCodecError;
    type Variant = Self;

    #[inline]
    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), Self::Error> {
        let val = seed.deserialize(&mut *self.de)?;
        Ok((val, self))
    }
}

impl<'de> VariantAccess<'de> for BinEnumAccess<'_, 'de> {
    type Error = BinCodecError;

    #[inline]
    fn unit_variant(self) -> Result<(), Self::Error> {
        Ok(())
    }

    #[inline]
    fn newtype_variant_seed<T: DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<T::Value, Self::Error> {
        seed.deserialize(self.de)
    }

    #[inline]
    fn tuple_variant<V: Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        de::Deserializer::deserialize_tuple(self.de, len, visitor)
    }

    #[inline]
    fn struct_variant<V: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        de::Deserializer::deserialize_struct(self.de, "", fields, visitor)
    }
}
