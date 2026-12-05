// SPDX-License-Identifier: GPL-3.0-or-later
//! Serializer half of the deterministic IEEE-754 little-endian binary codec.

use serde::ser::{
    self, Serialize, SerializeMap, SerializeSeq, SerializeStruct,
    SerializeStructVariant, SerializeTuple, SerializeTupleStruct,
    SerializeTupleVariant,
};

use super::BinCodecError;

pub(super) struct BinSerializer {
    pub(super) out: Vec<u8>,
}

impl BinSerializer {
    #[inline]
    fn write_len(&mut self, len: usize) {
        let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
        self.out.extend_from_slice(&len_u64.to_le_bytes());
    }
}

macro_rules! impl_serialize_le_nums {
    ($($method:ident : $ty:ty),* $(,)?) => {
        $(
            #[inline]
            fn $method(self, v: $ty) -> Result<(), Self::Error> {
                self.out.extend_from_slice(&v.to_le_bytes());
                Ok(())
            }
        )*
    };
}

macro_rules! impl_serialize_compound_elem {
    ($trait_name:ident, $fn_name:ident) => {
        impl $trait_name for &mut BinSerializer {
            type Ok = ();
            type Error = BinCodecError;
            #[inline]
            fn $fn_name<T: Serialize + ?Sized>(
                &mut self,
                value: &T,
            ) -> Result<(), Self::Error> {
                value.serialize(&mut **self)
            }
            #[inline]
            fn end(self) -> Result<(), Self::Error> {
                Ok(())
            }
        }
    };
}

macro_rules! impl_serialize_compound_field {
    ($trait_name:ident) => {
        impl $trait_name for &mut BinSerializer {
            type Ok = ();
            type Error = BinCodecError;
            #[inline]
            fn serialize_field<T: Serialize + ?Sized>(
                &mut self,
                _key: &'static str,
                value: &T,
            ) -> Result<(), Self::Error> {
                value.serialize(&mut **self)
            }
            #[inline]
            fn end(self) -> Result<(), Self::Error> {
                Ok(())
            }
        }
    };
}

impl ser::Serializer for &mut BinSerializer {
    type Ok = ();
    type Error = BinCodecError;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    #[inline]
    fn serialize_bool(self, v: bool) -> Result<(), Self::Error> {
        self.out.push(u8::from(v));
        Ok(())
    }

    #[inline]
    fn serialize_u8(self, v: u8) -> Result<(), Self::Error> {
        self.out.push(v);
        Ok(())
    }

    impl_serialize_le_nums!(
        serialize_i8: i8,
        serialize_i16: i16,
        serialize_i32: i32,
        serialize_i64: i64,
        serialize_i128: i128,
        serialize_u16: u16,
        serialize_u32: u32,
        serialize_u64: u64,
        serialize_u128: u128,
        serialize_f32: f32,
        serialize_f64: f64,
    );

    #[inline]
    fn serialize_char(self, v: char) -> Result<(), Self::Error> {
        self.out.extend_from_slice(&u32::from(v).to_le_bytes());
        Ok(())
    }

    #[inline]
    fn serialize_str(self, v: &str) -> Result<(), Self::Error> {
        self.write_len(v.len());
        self.out.extend_from_slice(v.as_bytes());
        Ok(())
    }

    #[inline]
    fn serialize_bytes(self, v: &[u8]) -> Result<(), Self::Error> {
        self.write_len(v.len());
        self.out.extend_from_slice(v);
        Ok(())
    }

    #[inline]
    fn serialize_none(self) -> Result<(), Self::Error> {
        self.out.push(0);
        Ok(())
    }

    #[inline]
    fn serialize_some<T: Serialize + ?Sized>(
        self,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.out.push(1);
        value.serialize(self)
    }

    #[inline]
    fn serialize_unit(self) -> Result<(), Self::Error> {
        Ok(())
    }

    #[inline]
    fn serialize_unit_struct(
        self,
        _name: &'static str,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    #[inline]
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        variant_index: u32,
        _variant: &'static str,
    ) -> Result<(), Self::Error> {
        self.serialize_u32(variant_index)
    }

    #[inline]
    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        value.serialize(self)
    }

    #[inline]
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        variant_index: u32,
        _variant: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.serialize_u32(variant_index)?;
        value.serialize(self)
    }

    fn serialize_seq(
        self,
        len: Option<usize>,
    ) -> Result<Self::SerializeSeq, Self::Error> {
        let len = len.ok_or(BinCodecError::UnknownLength)?;
        self.write_len(len);
        Ok(self)
    }

    fn serialize_tuple(
        self,
        _len: usize,
    ) -> Result<Self::SerializeTuple, Self::Error> {
        Ok(self)
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Ok(self)
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        self.serialize_u32(variant_index)?;
        Ok(self)
    }

    fn serialize_map(
        self,
        len: Option<usize>,
    ) -> Result<Self::SerializeMap, Self::Error> {
        let len = len.ok_or(BinCodecError::UnknownLength)?;
        self.write_len(len);
        Ok(self)
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(self)
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        self.serialize_u32(variant_index)?;
        Ok(self)
    }
}

impl_serialize_compound_elem!(SerializeSeq, serialize_element);
impl_serialize_compound_elem!(SerializeTuple, serialize_element);
impl_serialize_compound_elem!(SerializeTupleStruct, serialize_field);
impl_serialize_compound_elem!(SerializeTupleVariant, serialize_field);
impl_serialize_compound_field!(SerializeStruct);
impl_serialize_compound_field!(SerializeStructVariant);

impl SerializeMap for &mut BinSerializer {
    type Ok = ();
    type Error = BinCodecError;
    #[inline]
    fn serialize_key<T: Serialize + ?Sized>(
        &mut self,
        key: &T,
    ) -> Result<(), Self::Error> {
        key.serialize(&mut **self)
    }
    #[inline]
    fn serialize_value<T: Serialize + ?Sized>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        value.serialize(&mut **self)
    }
    #[inline]
    fn end(self) -> Result<(), Self::Error> {
        Ok(())
    }
}
