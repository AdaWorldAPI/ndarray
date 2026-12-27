-- Expected values of tests/data/pg_numeric.tsv, from PostgreSQL:
--   psql -qAt -F '|' -f examples/dynamic_width/pg_numeric.sql > tests/data/pg_numeric.tsv
-- kind | x values | y values | mask bits | result, NULL as \N
\pset null '\\N'
set seed to 0.42;
create temp table r as
select c, i,
  case when random() < 0.12 then null when random() < 0.08 then 0::numeric(20,2) else
    round(((random() - 0.5) * power(10, d))::numeric * case when d > 14 then 1000000000000000007 else 1 end, s) end x,
  case when random() < 0.1 then null else round(((random() - 0.4) * power(10, e))::numeric, t) end y,
  random() < p m
from (select c, (random() * 22)::int d, (random() * 6)::int s, (random() * 9)::int e, (random() * 4)::int t,
             (random() * 90)::int n, random() + 0.2 p from generate_series(1, 90) c) q,
     lateral generate_series(1, n) i;
select 'sum', string_agg(coalesce(x::text, '\N'), ' ' order by i), '', string_agg(m::int::text, '' order by i),
       sum(x) filter (where m) from r group by c order by c;
select 'product', string_agg(coalesce(x::text, '\N'), ' ' order by i), string_agg(coalesce(y::text, '\N'), ' ' order by i),
       string_agg(m::int::text, '' order by i), sum(x * y) filter (where m) from r group by c order by c;
-- A bag: every row of r joined to its y' = |y| mod 5 copies.
select 'bag', string_agg(coalesce(x::text, '\N'), ' ' order by i), string_agg(k::text, ' ' order by i), string_agg('1', '' order by i),
       (select sum(a.x) from r a, lateral generate_series(1, mod(abs(coalesce(trunc(a.y), 0)), 5)::int) copies where a.c = b.c)
from (select *, mod(abs(coalesce(trunc(y), 0)), 5)::int k from r) b group by c order by c;
-- Longer than one interval between carries, each value of its row number i.
select 'long', n, '', '', sum(((i::bigint * 7919) % 16777216 - 8388608)::numeric / 100) ::numeric(40,2)
from unnest(array[9998, 9999, 10000, 20001, 300000]) n, lateral generate_series(1, n) i group by n order by n;
-- Chosen: cancellation, zero, only NULL, scales that differ.
select 'sum', t, '', repeat('1', cardinality(v)), (select sum(nullif(e, '\N')::numeric) from unnest(v) e)
from (select t, string_to_array(t, ' ') v from unnest(array[
  '5.00 -5', '0 0.000', '\N \N', '\N 0.00', '0.005 -0.0049', '-0.005 0.0049', '1 2 3', '100 200.5 \N',
  '99999999999999999999.99 0.01 -100000000000000000000', '255 -256', '-0.1 0.1 \N 0']) t) q;
